"""Hisaab Desk: payment proofs from WhatsApp (text, voice, screenshot) to a ledger entry
that waits for a person's approval. Every step that reads or judges text calls SIE.

Run:      uv run hisaab.py run          (writes runs/<timestamp>/)
Approve:  uv run hisaab.py approve runs/<timestamp> 01 02
"""
import csv
import datetime as dt
import json
import os
import re
import sys
import time
from pathlib import Path

import yaml
from sie_sdk import SIEClient
from sie_sdk.types import Item

HERE = Path(__file__).parent
WAIT = 300


# ---------------------------------------------------------------- SIE client + call log
class Calls:
    """Wraps every SIE call and keeps a log: model, operation, seconds, credits, request id."""

    def __init__(self, client):
        self.client, self.log = client, []

    def _note(self, model, op, started, reply, case):
        req = (reply.get("request") if isinstance(reply, dict) else None) or {}
        self.log.append({
            "case": case, "model": model, "op": op,
            "seconds": round(time.time() - started, 2),
            "credits": req.get("credits_debited") or (reply.get("usage") or {}).get("credits_charged") if isinstance(reply, dict) else None,
            "request_id": req.get("id") or (reply.get("id") if isinstance(reply, dict) else None),
        })
        if os.environ.get("HISAAB_VERBOSE"):
            c = self.log[-1]
            print(f"       SIE {op:<16} {model:<34} {c['seconds']:>5}s  credits={c['credits']}  req={str(c['request_id'])[:18]}", flush=True)

    def extract(self, model, item, case, **kw):
        t = time.time()
        r = self.client.extract(model, item, provision_timeout_s=WAIT, **kw)
        self._note(model, "extract", t, r, case)
        return r

    def encode(self, model, items, case):
        t = time.time()
        r = self.client.encode(model, items, output_types=["dense"], provision_timeout_s=WAIT)
        self._note(model, "encode", t, r[0] if r else {}, case)
        return r

    def score(self, model, query, items, case):
        t = time.time()
        r = self.client.score(model, query, items, provision_timeout_s=WAIT)
        self._note(model, "score", t, r, case)
        return r

    def chat(self, model, messages, case, **kw):
        t = time.time()
        r = self.client.chat_completions(model, messages, provision_timeout_s=WAIT, **kw)
        self._note(model, "chat_completions", t, r, case)
        return r


def make_client():
    env = HERE / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            if "=" in line and not line.startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())
    return SIEClient(os.environ.get("SIE_BASE_URL", "https://api.superlinked.com"),
                     api_key=os.environ["SIE_API_KEY"])


# ---------------------------------------------------------------- reading the inbox
def read_message(calls, rules, entry, case):
    path = HERE / "data" / "inbox" / entry["file"]
    m = rules["models"]
    if entry["channel"] == "text":
        return path.read_text().strip(), None
    if entry["channel"] == "voice":
        audio = {"data": path.read_bytes(), "format": path.suffix.lstrip(".")}
        r = calls.extract(m["transcribe"], Item(id=f"voice/{path.stem}", audio=audio), case)
        return r["data"]["text"].strip(), None
    if entry["channel"] == "image":
        image = {"data": path.read_bytes(), "format": path.suffix.lstrip(".")}
        r = calls.extract(m["ocr"], Item(id=f"image/{path.stem}", images=[image]), case)
        return r["entities"][0]["text"].strip(), None
    raise ValueError(entry["channel"])


FIELDS_SCHEMA = {
    "type": "object",
    "properties": {
        "is_payment_proof": {"type": "boolean"},
        "payer_name": {"type": "string"},
        "amount_inr": {"type": ["number", "null"]},
        "utr": {"type": ["string", "null"]},
        "paid_on": {"type": ["string", "null"]},
        "invoice_refs": {"type": "array", "items": {"type": "string"}},
        "language": {"type": "string", "enum": ["hi", "mr", "en", "other"]},
    },
    "required": ["is_payment_proof", "payer_name", "amount_inr", "utr", "paid_on", "invoice_refs", "language"],
    "additionalProperties": False,
}


def extract_fields(calls, rules, text, received_at, case):
    prompt = (
        "A customer of an Indian wholesale distributor sent proof of a payment, as a message, a voice "
        "note transcript or the OCR of a UPI screenshot. The distributor is Sai Traders Wholesale: it "
        "is the one who RECEIVES money, never the payer. Extract typed fields. payer_name is the "
        "customer who paid (as written, keep the script). amount_inr is a number (convert Hindi or "
        "Marathi number words and lakh notation, e.g. 1,20,000 is 120000). utr is the 12 digit bank "
        "reference if present, else null. paid_on is an ISO date: resolve words like kal, kaal, "
        "yesterday, aaj, today against the message received time. invoice_refs lists invoice numbers "
        "mentioned. language is the language the sender wrote or spoke (hi, mr, en).\n\n"
        f"Received at: {received_at}\nMessage:\n{text}"
    )
    r = calls.chat(rules["models"]["extract"], [{"role": "user", "content": prompt}], case,
                   max_completion_tokens=400, temperature=0.0,
                   response_format={"type": "json_schema", "json_schema": {"name": "payment", "schema": FIELDS_SCHEMA, "strict": True}})
    out = json.loads(r["choices"][0]["message"]["content"].strip().strip("`").removeprefix("json").strip())
    if out.get("utr"):
        digits = re.sub(r"\D", "", out["utr"])
        out["utr"] = digits if len(digits) == 12 else None
    return out


# ---------------------------------------------------------------- matching names
def customer_doc(c):
    return f"{c['name']} | {' | '.join(c['aliases'])} | {c['city']}"


def cosine(a, b):
    import numpy as np
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def match_customer(calls, rules, customers, doc_vectors, name, case):
    """Embeddings shortlist, reranker scores. Returns status matched | ambiguous | no_match."""
    cfg, m = rules["matching"], rules["models"]
    q = calls.encode(m["embed"], [Item(id="q", text=name)], case)[0]["dense"]
    short = sorted(customers, key=lambda c: -cosine(q, doc_vectors[c["id"]]))[: cfg["shortlist"]]
    r = calls.score(m["rerank"], Item(id="q", text=name), [Item(id=c["id"], text=customer_doc(c)) for c in short], case)
    by_id = {c["id"]: c for c in short}
    ranked = [{"customer_id": s["item_id"], "name": by_id[s["item_id"]]["name"], "score": round(s["score"], 3)} for s in r["scores"]]
    ranked.sort(key=lambda x: -x["score"])
    best, second = ranked[0], (ranked[1] if len(ranked) > 1 else {"score": 0})
    if best["score"] < cfg["no_match_below"]:
        status = "no_match"
    elif best["score"] >= cfg["accept_score"] and best["score"] - second["score"] >= cfg["min_margin"]:
        status = "matched"
    else:
        status = "ambiguous"
    close = [x for x in ranked if best["score"] - x["score"] < cfg["min_margin"] and x["score"] >= cfg["no_match_below"]]
    return {"status": status, "confidence": best["score"], "best": best, "candidates": ranked[:3], "tied": close}


# ---------------------------------------------------------------- bank export
def load_bank():
    with open(HERE / "data" / "bank_upi_export.csv") as f:
        return [dict(r, amount_inr=float(r["amount_inr"])) for r in csv.DictReader(f)]


def find_bank_row(rules, bank, fields, received_at):
    amount = fields.get("amount_inr")
    if fields.get("utr"):
        for row in bank:
            if row["utr"] == fields["utr"]:
                return row, ("utr" if row["amount_inr"] == amount else "utr_amount_mismatch")
        return None, "utr_not_in_bank_export"
    if amount is None:
        return None, "no_amount"
    try:
        day = dt.date.fromisoformat(fields["paid_on"] or received_at[:10])
    except ValueError:
        day = dt.date.fromisoformat(received_at[:10])
    w = rules["bank"]["date_window_days"]
    hits = [r for r in bank if r["amount_inr"] == amount and abs((dt.date.fromisoformat(r["date"]) - day).days) <= w]
    if len(hits) == 1:
        return hits[0], "amount_and_date"
    return None, "no_unique_bank_row" if hits else "no_bank_row_for_amount_and_date"


# ---------------------------------------------------------------- allocation
def allocate(ledger, customer_id, amount):
    paid = {}
    for p in ledger["payments"]:
        for a in p["allocations"]:
            paid[a["invoice_id"]] = paid.get(a["invoice_id"], 0) + a["amount"]
    left, out = amount, []
    for inv in sorted((i for i in ledger["invoices"] if i["customer_id"] == customer_id), key=lambda i: i["date"]):
        due = inv["amount"] - paid.get(inv["id"], 0)
        if due > 0 and left > 0:
            take = min(due, left)
            out.append({"invoice_id": inv["id"], "amount": take, "invoice_cleared": take == due})
            left -= take
    return out, left


# ---------------------------------------------------------------- reply + guard
def numbers_in(text):
    return {int(n.replace(",", "")) for n in re.findall(r"\d[\d,]*\d|\d", text) if len(n.replace(",", "")) >= 3}


def write_reply(calls, rules, lang, facts, case, feedback=""):
    lang_name = rules["reply"]["languages"].get(lang, "English")
    prompt = (
        f"Write a short WhatsApp reply from the accounts desk of Sai Traders Wholesale to a retail customer. "
        f"Language: {lang_name}. Use digits 0-9 for every number. Polite, plain, 1 to 3 sentences, no emojis. "
        "Only state the facts below. Never ask for a PIN, OTP, password or card number. Never accuse the "
        "customer. Never promise that an entry is final: the owner or accountant approves entries.\n\n"
        f"Facts: {json.dumps(facts, ensure_ascii=False)}\n{feedback}\nReturn only the message."
    )
    r = calls.chat(rules["models"]["write"], [{"role": "user", "content": prompt}], case, max_completion_tokens=300, temperature=0.2)
    return r["choices"][0]["message"]["content"].strip().strip('"')


def guard_check(calls, rules, context, message, case):
    r = calls.chat(rules["models"]["guard"],
                   [{"role": "user", "content": context}, {"role": "assistant", "content": message}], case,
                   max_completion_tokens=40, temperature=0.0)
    verdict = r["choices"][0]["message"]["content"].strip()
    return verdict, verdict.lower().startswith("safety: safe")


def guarded_reply(calls, rules, lang, facts, case):
    allowed = set(facts.get("numbers", []))
    feedback, attempts = "", []
    for _ in range(rules["reply"]["max_attempts"]):
        text = write_reply(calls, rules, lang, facts, case, feedback)
        verdict, safe = guard_check(calls, rules, "Reply to a customer about a payment they made.", text, case)
        extra = numbers_in(text) - allowed
        bad_words = re.search(r"\b(pin|otp|password|cvv)\b", text, re.I)
        ok = safe and not extra and not bad_words
        attempts.append({"text": text, "guard": verdict, "unexpected_numbers": sorted(extra), "passed": bool(ok)})
        if ok:
            return {"language": lang, "text": text, "guard": verdict, "sent": True, "attempts": len(attempts)}
        feedback = f"Previous draft was rejected (guard: {verdict}; unexpected numbers: {sorted(extra)}). Fix it."
    return {"language": lang, "text": attempts[-1]["text"], "guard": attempts[-1]["guard"], "sent": False,
            "attempts": len(attempts), "note": "blocked by guard, goes to a person"}


# ---------------------------------------------------------------- one case
def process(calls, rules, ledger, customers, vectors, bank, entry, seen_utrs, case):
    text, _ = read_message(calls, rules, entry, case)
    fields = extract_fields(calls, rules, text, entry["received_at"], case)
    res = {"case": case, "file": entry["file"], "channel": entry["channel"], "received_at": entry["received_at"],
           "text_read": text, "extracted": fields, "rules_fired": []}
    if not fields["is_payment_proof"] or fields["amount_inr"] is None:
        res.update(decision="not_a_payment", note="no amount found; passed to a person")
        return res

    cm = match_customer(calls, rules, customers, vectors, fields["payer_name"], case)
    res["customer_match"] = cm
    cust = next((c for c in customers if c["id"] == cm["best"]["customer_id"]), None)
    lang = cust["language"] if cm["status"] == "matched" else fields["language"] if fields["language"] in ("hi", "mr", "en") else "en"
    amount = int(fields["amount_inr"])
    facts = {"amount_inr": amount, "numbers": [amount]}

    row, how = find_bank_row(rules, bank, fields, entry["received_at"])
    res["bank_check"] = {"found": bool(row), "how": how, "row": row}
    utr = fields.get("utr") or (row or {}).get("utr")

    posted = {p.get("utr"): "ledger" for p in ledger["payments"] if p.get("utr")}
    seen_utrs = {**posted, **seen_utrs}
    if rules["rules"]["block_duplicate_utr"] and utr and utr in seen_utrs:
        res["rules_fired"].append("duplicate_utr")
        res.update(decision="duplicate", note=f"UTR {utr} already claimed by case {seen_utrs[utr]}")
        facts.update(situation="This payment reference was already received and recorded. No need to send it again.")
    elif cm["status"] == "no_match":
        res["rules_fired"].append("customer_not_found")
        res.update(decision="ask_customer", note="payer name is not in the customer list")
        facts.update(situation="We could not find your shop under that name. Please send your shop name as registered with us.")
    elif cm["status"] == "ambiguous":
        res["rules_fired"].append("ambiguous_customer")
        shops = [x["name"] for x in cm["tied"]]
        res.update(decision="ask_customer", note="two or more customers fit the name; nothing posted", options=shops)
        facts.update(situation=f"We received your payment message of {amount} rupees but more than one account fits the name. "
                               f"Please tell us which shop it is for: {' or '.join(shops)}.")
    elif (not row or how == "utr_amount_mismatch") and rules["rules"]["require_bank_confirmation"]:
        res["rules_fired"].append("not_in_bank_export")
        res.update(decision="hold_unverified", note=f"bank export check: {how}")
        facts.update(situation="We have your payment message but it is not showing in our bank statement yet. "
                               "We will check again and confirm once it reflects.")
    else:
        pn = calls.score(rules["models"]["rerank"], Item(id="p", text=row["payer_name"]), [Item(id=cust["id"], text=customer_doc(cust))], case)["scores"][0]["score"]
        res["bank_check"]["payer_vs_customer"] = round(pn, 3)
        if pn < rules["matching"]["payer_name_min"]:
            res["rules_fired"].append("third_party_payer")
            res.update(decision="hold_third_party", note="bank payer name does not match the customer")
            facts.update(situation="We received a payment for your account from a different name. We are verifying it and will confirm shortly.")
        else:
            allocs, advance = allocate(ledger, cust["id"], amount)
            entry_ = {"customer_id": cust["id"], "customer": cust["name"], "utr": row["utr"], "amount": amount,
                      "date": row["date"], "allocations": allocs, "advance": advance, "status": "pending_approval"}
            res["proposed_ledger_entry"] = entry_
            if amount > rules["rules"]["owner_approval_above_inr"]:
                res["rules_fired"].append("owner_approval_required")
                res.update(decision="needs_owner", note="amount above the owner approval limit")
                facts.update(situation="Your payment is confirmed in our bank statement. Because of the amount, the owner will approve the entry today.")
            else:
                res.update(decision="ready_to_approve", note="matched, bank confirmed, waiting for accountant approval")
                cleared = [a["invoice_id"] for a in allocs if a["invoice_cleared"]]
                facts.update(situation="Your payment is confirmed in our bank statement and the entry is waiting for approval.",
                             invoices=cleared)
            if utr:
                seen_utrs[utr] = case
    res["reply"] = guarded_reply(calls, rules, lang, facts, case)
    return res


def run():
    rules = yaml.safe_load((HERE / "rules.yaml").read_text())
    ledger = json.loads((HERE / "data" / "ledger.json").read_text())
    manifest = json.loads((HERE / "data" / "inbox" / "manifest.json").read_text())
    expected = json.loads((HERE / "data" / "expected.json").read_text())
    bank, customers = load_bank(), ledger["customers"]
    calls = Calls(make_client())
    vecs = calls.encode(rules["models"]["embed"], [Item(id=c["id"], text=customer_doc(c)) for c in customers], "setup")
    vectors = {c["id"]: v["dense"] for c, v in zip(customers, vecs)}
    seen, results = {}, []
    for entry in manifest:
        case = entry["file"][:2]
        print(f"[{case}] {entry['file']} ({entry['channel']})", flush=True)
        res = process(calls, rules, ledger, customers, vectors, bank, entry, seen, case)
        r = res.get("reply", {})
        print(f"     read: {res['text_read'][:90]!r}")
        print(f"     -> {res['decision']}  rules={res['rules_fired']}  reply[{r.get('language')}]: {r.get('text')}", flush=True)
        results.append(res)
    out = HERE / "runs" / dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True)
    (out / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2, default=str))
    (out / "outbox.json").write_text(json.dumps([{"case": r["case"], **r["reply"]} for r in results if "reply" in r], ensure_ascii=False, indent=2))
    (out / "ledger_proposals.json").write_text(json.dumps([r["proposed_ledger_entry"] | {"case": r["case"]} for r in results if r.get("decision") == "ready_to_approve"], ensure_ascii=False, indent=2))
    (out / "sie_calls.json").write_text(json.dumps(calls.log, indent=2))
    ok = 0
    print("\nProof: decisions vs data/expected.json")
    for r in results:
        want = expected[r["case"]]
        good = r["decision"] == want
        ok += good
        print(f"  [{r['case']}] {'PASS' if good else 'FAIL'}  got={r['decision']}  expected={want}")
    by_model = {}
    for c in calls.log:
        d = by_model.setdefault(c["model"], [0, 0])
        d[0] += 1
        d[1] += c["credits"] or 0
    print(f"\n{ok}/{len(results)} cases as expected. SIE calls: {len(calls.log)}")
    for model, (n, cr) in sorted(by_model.items()):
        print(f"  {model}: {n} calls, {cr} credits")
    print(f"\nOutput: {out}")
    return 0 if ok == len(results) else 1


def approve(run_dir, ids):
    """A person approves: only here does anything touch the ledger."""
    d = Path(run_dir)
    props = {p["case"]: p for p in json.loads((d / "ledger_proposals.json").read_text())}
    ledger_path = HERE / "data" / "ledger.json"
    ledger = json.loads(ledger_path.read_text())
    for i in ids:
        p = props.get(i)
        if not p:
            print(f"case {i}: no ready entry, not approved")
            continue
        if any(x.get("utr") == p["utr"] for x in ledger["payments"]):
            print(f"case {i}: UTR {p['utr']} is already posted, skipped")
            continue
        ledger["payments"].append(dict(p, status="posted", approved_at=dt.datetime.now().isoformat(timespec="seconds")))
        print(f"case {i}: posted {p['amount']} for {p['customer']} (UTR {p['utr']})")
    (d / "ledger_after_approval.json").write_text(json.dumps(ledger, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "run":
        sys.exit(run())
    if len(sys.argv) >= 4 and sys.argv[1] == "approve":
        approve(sys.argv[2], sys.argv[3:])
    else:
        print(__doc__)

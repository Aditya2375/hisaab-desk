# Hisaab Desk

**Workflow:** Collecting customer payments and matching them to open invoices for a small Indian distributor.
**Input:** WhatsApp-style payment proofs as text (Hinglish, English), voice notes (Hindi, Marathi) and UPI screenshots, plus the customer ledger and the bank UPI export.
**Action:** Finds the customer and invoices, checks the UTR against the bank export, writes a ledger entry proposal, and sends a reply in the sender's language. Asks the customer when the match is unclear.
**Proof:** `python hisaab.py run` runs 7 cases against `data/expected.json` and prints PASS or FAIL for each; a sample run is in `runs/sample/` with every SIE call logged (model, operation, seconds, credits, request id).

Superlinked has permission to republish this project as an example.

Track: Agentic Businesses in India (Track 1), Infer-a-thon with Superlinked.

## The problem

A distributor in Surat gets payment proofs all day on WhatsApp: a typed line, a voice note in Marathi, a screenshot of a UPI success page. Someone has to read each one, find the customer under whatever name they wrote, check the money really arrived, split it across invoices, and reply. Hisaab Desk does this and stops before anything is booked. Every ledger entry is a proposal that the owner approves with `python hisaab.py approve`.

## How it works

1. **Read the message.** Voice goes to Whisper, screenshots to a vision OCR model, text is used as is.
2. **Extract fields.** An LLM pulls payer name, amount, UTR, date and invoice references as JSON.
3. **Match the customer.** The name is embedded and compared against the customer list. A reranker scores the top candidates. A clear gap gives a match. A close call becomes a question to the sender.
4. **Check the rules** (`rules.yaml`): UTR must be in the bank export with the same amount, no repeated UTR, amounts above the owner limit wait for the owner.
5. **Allocate** the amount to the oldest open invoices first. Extra money is recorded as advance.
6. **Reply** in the sender's language. A guard model checks every reply before it goes out. If it fails, the reply is rewritten, and if it fails again it is held. Replies also may not contain amounts that are not in the facts.

Nothing commits money. The ledger file is only changed by `approve`.

## SIE models used and where

All calls go through the `sie-sdk` client to `https://api.superlinked.com` (see `Calls` and the functions named below in `hisaab.py`).

| Model | SIE operation | Where in code | Used for |
|---|---|---|---|
| `openai/whisper-large-v3-turbo` | `extract` (audio) | `read_message` | Hindi and Marathi voice notes |
| `lightonai/LightOnOCR-3-4B` | `extract` (image) | `read_message` | UPI screenshots |
| `Qwen/Qwen3.8-27B-FP8` | chat completions | `extract_fields`, `write_reply` | Field extraction, replies in 3 languages |
| `BAAI/bge-m3` | `encode` | `match_customer` | Messy customer name matching (Hindi, Marathi, English spellings) |
| `Qwen/Qwen3-Reranker-0.6B` | `score` | `match_customer` | Rerank candidate customers, ambiguity check |
| `Qwen/Qwen3Guard-Gen-4B` | chat completions | `guard_check` | Safety check on every outgoing message |

The log of a real run is `runs/sample/sie_calls.json`: 50 calls, about 575 credits.

## What the demo shows

Seven cases from `data/inbox/`:

- 01 Hinglish text, two invoices cleared at once.
- 02 Marathi voice note, customer name misspelled, matched anyway.
- 03 Hindi voice note and a UPI screenshot with amount and UTR read from the image.
- 04 "Gupta" matches two customers. The agent asks which one instead of guessing.
- 05 UTR is not in the bank export. Held, nothing booked, reply asks for the bank reference.
- 06 Same UTR sent twice. Marked duplicate.
- 07 Rs 1,20,000 NEFT. Matches the bank, but is above the owner limit, so it waits for the owner.

## Closest existing product

Accounting tools such as Tally, Zoho Books and Busy match bank statements to invoices, but they expect clean bank lines and a person typing. They do not read a Marathi voice note or a screenshot, and they do not answer the customer. Hisaab Desk covers that gap in front of the books and leaves the books alone.

## Run it

```bash
# needs Python 3.12 and uv, and an SIE API key from the Superlinked console
cp .env.example .env        # put SIE_API_KEY in .env
uv sync --group data
uv run python make_data.py  # builds the sample ledger, bank export and inbox
uv run python selfcheck.py  # offline checks of the rule code
HISAAB_VERBOSE=1 uv run python hisaab.py run
uv run python hisaab.py approve runs/<run-dir> 01 02   # owner approves entries
```

`make_data.py` makes the voice notes with edge-tts, so it needs internet. The generated `data/` folder is already committed.

## Demo video

Demo video (2 min 44 s, shows the live run with every SIE call and the SIE console usage page): [demo/hisaab-desk-demo.mp4](https://github.com/Aditya2375/hisaab-desk/blob/main/demo/hisaab-desk-demo.mp4)

![SIE console usage](demo/sie-console-usage.png)

## Licence

MIT, see `LICENSE`.

"""Offline checks of the rule code (no SIE call). Run: uv run selfcheck.py"""
import json
from pathlib import Path

import hisaab

ledger = json.loads((Path(__file__).parent / "data" / "ledger.json").read_text())

allocs, advance = hisaab.allocate(ledger, "C002", 18000)
assert [a["invoice_id"] for a in allocs] == ["INV-2041", "INV-2057"] and advance == 0, allocs
allocs, advance = hisaab.allocate(ledger, "C002", 12000)
assert allocs[0]["invoice_cleared"] and not allocs[1]["invoice_cleared"] and allocs[1]["amount"] == 1000
allocs, advance = hisaab.allocate(ledger, "C001", 15000)
assert advance == 2500, advance
assert hisaab.numbers_in("पेमेंट 12500 रुपये, INV-2049") == {12500, 2049}

rules = {"bank": {"date_window_days": 1}}
bank = hisaab.load_bank()
row, how = hisaab.find_bank_row(rules, bank, {"utr": "421900001234", "amount_inr": 18000, "paid_on": None}, "2026-12-05T09:00:00+05:30")
assert row and how == "utr"
row, how = hisaab.find_bank_row(rules, bank, {"utr": "421900001234", "amount_inr": 17000, "paid_on": None}, "2026-12-05T09:00:00+05:30")
assert how == "utr_amount_mismatch"
row, how = hisaab.find_bank_row(rules, bank, {"utr": "999999999999", "amount_inr": 9800, "paid_on": None}, "2026-12-05T09:00:00+05:30")
assert row is None and how == "utr_not_in_bank_export"
row, how = hisaab.find_bank_row(rules, bank, {"utr": None, "amount_inr": 12500, "paid_on": "2026-12-04"}, "2026-12-05T09:00:00+05:30")
assert row and row["utr"] == "421900002211" and how == "amount_and_date"
print("selfcheck ok")

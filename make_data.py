"""Rebuild data/: ledger, bank UPI export, and the inbox (text, voice notes, UPI screenshots).

Everything is synthetic. Voice notes use Microsoft Edge TTS voices (needs network).
Run: uv run --group data make_data.py
"""
import asyncio
import csv
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).parent / "data"
INBOX = ROOT / "inbox"
INBOX.mkdir(parents=True, exist_ok=True)

CUSTOMERS = [
    {"id": "C001", "name": "Patil Kirana Store", "city": "Pune", "language": "mr", "credit_limit": 80000,
     "aliases": ["पाटील किराणा", "Patil Kirana", "Patil Stores", "पाटील किराणा स्टोअर"]},
    {"id": "C002", "name": "Sharma General Stores", "city": "Delhi", "language": "hi", "credit_limit": 90000,
     "aliases": ["शर्मा जनरल स्टोर्स", "Sharma Stores", "Sharma Gen Stores"]},
    {"id": "C003", "name": "Gupta Traders", "city": "Indore", "language": "hi", "credit_limit": 60000,
     "aliases": ["गुप्ता ट्रेडर्स", "Gupta Trdrs"]},
    {"id": "C004", "name": "Gupta Provision Mart", "city": "Indore", "language": "hi", "credit_limit": 50000,
     "aliases": ["गुप्ता प्रोविजन मार्ट", "Gupta Provision"]},
    {"id": "C005", "name": "Kulkarni Super Bazaar", "city": "Nashik", "language": "mr", "credit_limit": 120000,
     "aliases": ["कुलकर्णी सुपर बाजार", "Kulkarni Supermarket"]},
    {"id": "C006", "name": "Mehta Brothers", "city": "Surat", "language": "en", "credit_limit": 400000,
     "aliases": ["Mehta Bros", "M/s Mehta Brothers"]},
    {"id": "C007", "name": "Reddy & Sons Supermarket", "city": "Hyderabad", "language": "en", "credit_limit": 150000,
     "aliases": ["Reddy and Sons", "Reddy Supermarket"]},
    {"id": "C008", "name": "Joshi Dairy & General", "city": "Kolhapur", "language": "mr", "credit_limit": 40000,
     "aliases": ["जोशी डेअरी", "Joshi Dairy"]},
    {"id": "C009", "name": "Iyer Stores", "city": "Chennai", "language": "en", "credit_limit": 70000,
     "aliases": ["Iyer General Stores"]},
    {"id": "C010", "name": "Khan Kirana", "city": "Lucknow", "language": "hi", "credit_limit": 45000,
     "aliases": ["खान किराना"]},
]

INVOICES = [
    {"id": "INV-2041", "customer_id": "C002", "date": "2026-11-12", "amount": 11000},
    {"id": "INV-2057", "customer_id": "C002", "date": "2026-11-25", "amount": 7000},
    {"id": "INV-2049", "customer_id": "C001", "date": "2026-11-20", "amount": 12500},
    {"id": "INV-2060", "customer_id": "C005", "date": "2026-11-27", "amount": 30000},
    {"id": "INV-2033", "customer_id": "C006", "date": "2026-11-05", "amount": 120000},
    {"id": "INV-2052", "customer_id": "C007", "date": "2026-11-22", "amount": 9800},
    {"id": "INV-2044", "customer_id": "C003", "date": "2026-11-15", "amount": 5000},
    {"id": "INV-2046", "customer_id": "C004", "date": "2026-11-18", "amount": 5000},
    {"id": "INV-2038", "customer_id": "C008", "date": "2026-11-10", "amount": 4200},
]

# UTR, date, amount, payer name as the bank prints it, payer VPA
BANK = [
    ("421900001234", "2026-12-04", 18000, "SHARMA GEN STORES", "sharmastores@okhdfc"),
    ("421900002211", "2026-12-04", 12500, "PATIL KIRANA STORE", "patilkirana@oksbi"),
    ("421900003377", "2026-12-04", 30000, "KULKARNI SUPR BAZAR", "kulkarnisb@okicici"),
    ("421900004488", "2026-12-04", 5000, "R GUPTA", "rgupta88@ybl"),
    ("421900006600", "2026-12-04", 120000, "MEHTA BROTHERS", "mehtabros@icici"),
    ("421900007712", "2026-12-03", 4200, "JOSHI DAIRY", "joshidairy@okaxis"),
]

# (file, channel, received_at, content)
HINGLISH = ("Bhaiya Sharma Stores se bol raha hu. Kal 18000 ka payment kar diya UPI se, "
            "UTR 421900001234. Dono invoice clear kar dena.")
DUP = ("Bhaiya Sharma Stores. Maine abhi dobara bheja hai 18000, UTR 421900001234, "
       "check kar lo please.")
MEHTA = ("Hi, this is Mehta Brothers, Surat. We paid Rs 1,20,000 by NEFT yesterday against "
         "invoice INV-2033. UTR 421900006600. Please confirm.")
VOICE_MR = ("नमस्कार, मी पाटील किराणा बोलतोय. काल बारा हजार पाचशे रुपये फोन पे ने पाठवले आहेत. "
            "बिल बघून घ्या.")
VOICE_HI = ("भैया, गुप्ता जी बोल रहे हैं. आज सुबह पाँच हज़ार रुपये भेज दिए हैं, देख लेना.")

MESSAGES = [
    ("01_text_hinglish.txt", "text", "2026-12-05T09:10:00+05:30", HINGLISH),
    ("02_voice_marathi.mp3", "voice", "2026-12-05T09:14:00+05:30", None),
    ("03_upi_screenshot_kulkarni.png", "image", "2026-12-05T09:20:00+05:30", None),
    ("04_voice_hindi_gupta.mp3", "voice", "2026-12-05T09:31:00+05:30", None),
    ("05_upi_screenshot_reddy.png", "image", "2026-12-05T09:42:00+05:30", None),
    ("06_text_sharma_again.txt", "text", "2026-12-05T10:02:00+05:30", DUP),
    ("07_text_mehta_english.txt", "text", "2026-12-05T10:15:00+05:30", MEHTA),
]


def font(size):
    return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", size)


def upi_screenshot(path, amount, payer, payee, utr, when):
    img = Image.new("RGB", (720, 1000), "#f7f7fb")
    d = ImageDraw.Draw(img)
    d.rectangle((0, 0, 720, 120), fill="#5f259f")
    d.text((40, 40), "Payment Successful", font=font(40), fill="white")
    d.text((40, 190), f"Rs {amount:,.2f}", font=font(64), fill="#111")
    rows = [("From", payer), ("To", payee), ("UPI Ref No", utr), ("Date", when), ("Status", "SUCCESS")]
    for i, (k, v) in enumerate(rows):
        y = 340 + i * 110
        d.text((40, y), k, font=font(26), fill="#777")
        d.text((40, y + 36), v, font=font(34), fill="#111")
    img.save(path)


async def voices():
    import edge_tts
    for name, text, voice in [
        ("02_voice_marathi.mp3", VOICE_MR, "mr-IN-AarohiNeural"),
        ("04_voice_hindi_gupta.mp3", VOICE_HI, "hi-IN-MadhurNeural"),
    ]:
        await edge_tts.Communicate(text, voice).save(str(INBOX / name))


def main():
    (ROOT / "ledger.json").write_text(json.dumps({"customers": CUSTOMERS, "invoices": INVOICES, "payments": []}, ensure_ascii=False, indent=2))
    with open(ROOT / "bank_upi_export.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["utr", "date", "amount_inr", "payer_name", "payer_vpa"])
        w.writerows(BANK)
    for name, _channel, _at, text in MESSAGES:
        if text:
            (INBOX / name).write_text(text + "\n")
    upi_screenshot(INBOX / "03_upi_screenshot_kulkarni.png", 30000, "KULKARNI SUPR BAZAR", "Sai Traders Wholesale", "421900003377", "04 Dec 2026, 6:12 PM")
    upi_screenshot(INBOX / "05_upi_screenshot_reddy.png", 9800, "REDDY AND SONS", "Sai Traders Wholesale", "421900005555", "04 Dec 2026, 8:03 PM")
    asyncio.run(voices())
    manifest = [{"file": n, "channel": c, "received_at": a} for n, c, a, _ in MESSAGES]
    (INBOX / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print("data rebuilt:", len(manifest), "inbox items")


if __name__ == "__main__":
    main()

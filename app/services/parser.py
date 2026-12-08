import csv
import io
import random
import re
from datetime import datetime, timedelta

COLUMN_ALIASES = {
    "date": ["date", "txn date", "transaction date", "value date", "timestamp"],
    "description": ["description", "narration", "particulars", "details", "merchant", "memo"],
    "amount": ["amount", "debit", "withdrawal", "withdrawal amt", "txn amount", "spent"],
}

DATE_FORMATS = ("%Y-%m-%d", "%d-%m-%Y", "%d/%m/%Y", "%m/%d/%Y", "%Y/%m/%d", "%d %b %Y", "%d-%b-%Y")


def _parse_date(raw_date: str) -> str | None:
    cleaned = raw_date.strip().split(" ")[0]
    for fmt in DATE_FORMATS:
        try:
            return datetime.strptime(cleaned, fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue
    return None


def normalize_bank_csv(file_bytes: bytes) -> list[dict]:
    text_stream = io.StringIO(file_bytes.decode("utf-8-sig", errors="replace"))
    reader = csv.DictReader(text_stream)
    if not reader.fieldnames:
        raise ValueError("CSV file is empty or missing headers.")

    header_map = {h.strip().lower(): h for h in reader.fieldnames if h}
    mapped = {}
    for target, aliases in COLUMN_ALIASES.items():
        for alias in aliases:
            if alias in header_map:
                mapped[target] = header_map[alias]
                break

    if len(mapped) < 3:
        raise ValueError(
            f"Could not detect required columns (Date, Description, Amount). Found: {list(header_map.keys())}"
        )

    records = []
    for row in reader:
        iso_date = _parse_date(str(row.get(mapped["date"], "")))
        desc = str(row.get(mapped["description"], "")).strip()
        raw_amt = re.sub(r"[^\d.-]", "", str(row.get(mapped["amount"], "")))
        try:
            amount = float(raw_amt)
        except ValueError:
            continue

        if iso_date and desc and amount > 0:
            records.append({"date": iso_date, "description": desc, "amount": round(amount, 2)})

    return records


def generate_demo_transactions(days: int = 180) -> list[dict]:
    merchants = [
        ("UPI/DR/401928/SWIGGY/YESB", 280, 650),
        ("UPI/DR/883910/ZOMATO ORDER/HDFC", 320, 780),
        ("UPI/DR/119204/UBER INDIA/ICICI", 140, 420),
        ("UPI/DR/554012/BLINKIT GROCERIES/SBI", 350, 1200),
        ("POS/AMAZON PAY INDIA/MUMBAI", 800, 4500),
        ("UPI/DR/772310/NETFLIX COM/AXIS", 649, 649),
        ("UPI/DR/991023/SPOTIFY INDIA/YESB", 119, 119),
        ("UPI/DR/332109/CESC ELECTRICITY BILL/HDFC", 1800, 2900),
        ("UPI/DR/665412/JIO FIBER POSTPAID/ICICI", 999, 999),
        ("UPI/DR/441209/APOLLO PHARMACY/SBI", 250, 1100),
        ("UPI/DR/812390/BOOKMYSHOW TICKETS/HDFC", 450, 950),
        ("UPI/DR/209481/IRCTC RAIL CONNECT/SBI", 520, 1850),
    ]

    random.seed(42)
    today = datetime.today()
    records = []

    for day_offset in range(days, 0, -1):
        current_date = today - timedelta(days=day_offset)
        date_str = current_date.strftime("%Y-%m-%d")

        if current_date.day == 5:
            records.append({"date": date_str, "description": "UPI/DR/772310/NETFLIX COM/AXIS", "amount": 649.0})
            records.append({"date": date_str, "description": "UPI/DR/991023/SPOTIFY INDIA/YESB", "amount": 119.0})
            records.append({"date": date_str, "description": "UPI/DR/665412/JIO FIBER POSTPAID/ICICI", "amount": 999.0})

        for _ in range(random.randint(1, 3)):
            desc, low, high = random.choice(merchants[:6] + merchants[9:])
            amt = round(random.uniform(low, high), 2)
            records.append({"date": date_str, "description": desc, "amount": amt})

    records.append({
        "date": (today - timedelta(days=4)).strftime("%Y-%m-%d"),
        "description": "POS/CROMA ELECTRONICS/KOLKATA",
        "amount": 28999.0,
    })
    records.append({
        "date": (today - timedelta(days=12)).strftime("%Y-%m-%d"),
        "description": "UPI/DR/900112/UNKNOWN INTERNATIONAL MERCHANT",
        "amount": 14500.0,
    })

    return sorted(records, key=lambda x: x["date"])
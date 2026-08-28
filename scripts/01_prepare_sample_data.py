import csv
import random
from datetime import datetime, timedelta
from pathlib import Path

# setup paths
DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
DATA_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_FILE = DATA_DIR / "ibm_aml_sample.csv"

# sample configurations
NUM_ROWS = 10000
BANKS = [10, 20, 30, 45, 90]
CURRENCIES = ["US Dollar", "Euro", "Yen", "UK Pound"]
PAYMENT_FORMATS = ["Wire", "Credit Card", "ACH", "Cheque", "Rebalancing"]

NORMAL_ACCOUNTS = [f"ACC_{i:04d}" for i in range(1, 100)]
LAUNDERING_ACCOUNTS = [f"MULE_{i:02d}" for i in range(1, 15)]


def generate_sample_data() -> None:
    """generate a realistic 30-day dataset matching the ibm aml schema."""
    random.seed(42)
    start_time = datetime(2026, 1, 1, 0, 0, 0)
    end_time = datetime(2026, 1, 31, 23, 59, 59)
    total_seconds = int((end_time - start_time).total_seconds())

    rows = []
    header = [
        "Timestamp",
        "From Bank",
        "Account",
        "To Bank",
        "Account.1",
        "Amount Received",
        "Receiving Currency",
        "Amount Paid",
        "Payment Currency",
        "Payment Format",
        "Is Laundering",
    ]

    # generate random timestamp for each transaction across 30 days
    timestamps = [
        start_time + timedelta(seconds=random.randint(0, total_seconds))
        for _ in range(NUM_ROWS)
    ]
    timestamps.sort()  # sort chronologically

    for i in range(NUM_ROWS):
        timestamp_str = timestamps[i].strftime("%Y/%m/%d %H:%M")

        from_bank = random.choice(BANKS)
        to_bank = random.choice(BANKS)

        # 4% laundering rate evenly spread over time
        is_laundering = 1 if random.random() < 0.04 else 0

        if is_laundering:
            from_acc = random.choice(LAUNDERING_ACCOUNTS)
            to_acc = random.choice(LAUNDERING_ACCOUNTS)
            # laundering pattern: high velocity, larger varied amounts
            amount = round(random.uniform(2000, 25000), 2)
            payment_fmt = "Wire"
        else:
            from_acc = random.choice(NORMAL_ACCOUNTS)
            to_acc = random.choice(NORMAL_ACCOUNTS)
            amount = round(random.uniform(10, 1500), 2)
            payment_fmt = random.choice(PAYMENT_FORMATS)

        curr = random.choice(CURRENCIES)

        rows.append(
            [
                timestamp_str,
                from_bank,
                from_acc,
                to_bank,
                to_acc,
                amount,
                curr,
                amount,
                curr,
                payment_fmt,
                is_laundering,
            ]
        )

    with open(OUTPUT_FILE, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)

    print(f"generated {NUM_ROWS} sample transactions across 30 days at: {OUTPUT_FILE}")


if __name__ == "__main__":
    generate_sample_data()

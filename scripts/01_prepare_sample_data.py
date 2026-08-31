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
BANKS = [10, 20, 30, 45, 90, 110, 150]
CURRENCIES = ["US Dollar", "Euro", "Yen", "UK Pound"]
PAYMENT_FORMATS = ["Wire", "Credit Card", "ACH", "Cheque", "Rebalancing"]

NORMAL_ACCOUNTS = [f"ACC_{i:04d}" for i in range(1, 300)]
MERCHANT_ACCOUNTS = [f"MERCH_{i:03d}" for i in range(1, 30)]
LAUNDERING_ACCOUNTS = [f"MULE_{i:02d}" for i in range(1, 25)]


def generate_sample_data() -> None:
    """generate a realistic 30-day multi-currency dataset with overlapping distributions and realistic noise."""
    random.seed(42)
    start_time = datetime(2026, 1, 1, 0, 0, 0)
    end_time = datetime(2026, 1, 31, 23, 59, 59)
    total_seconds = int((end_time - start_time).total_seconds())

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

    # generate random timestamps across 30 days and sort chronologically
    timestamps = [
        start_time + timedelta(seconds=random.randint(0, total_seconds))
        for _ in range(NUM_ROWS)
    ]
    timestamps.sort()

    rows = []

    for i in range(NUM_ROWS):
        timestamp_str = timestamps[i].strftime("%Y/%m/%d %H:%M")
        from_bank = random.choice(BANKS)
        to_bank = random.choice(BANKS)
        curr = random.choice(CURRENCIES)

        # 3.5% baseline laundering probability
        is_true_laundering = random.random() < 0.035

        # FX scale factor for realistic currency generation (e.g. Yen is in hundreds/thousands)
        fx_scale = 140.0 if curr == "Yen" else 1.0

        if is_true_laundering:
            from_acc = random.choice(LAUNDERING_ACCOUNTS)
            # laundering patterns:
            # 1. structuring below reporting limits (e.g. $2,000 - $9,500)
            # 2. layering between mules or into normal accounts
            if random.random() < 0.7:
                to_acc = random.choice(LAUNDERING_ACCOUNTS)
                amount = round(random.uniform(2000, 9800) * fx_scale, 2)
            else:
                to_acc = random.choice(NORMAL_ACCOUNTS)
                amount = round(random.uniform(5000, 22000) * fx_scale, 2)

            payment_fmt = random.choice(["Wire", "ACH", "Rebalancing"])
            is_laundering = 1
        else:
            # legitimate patterns:
            # 1. everyday retail ($5 - $800)
            # 2. commercial merchant payroll/invoicing ($1,500 - $25,000) with overlapping amounts
            if random.random() < 0.15:
                # high-volume commercial legitimate transaction (overlaps with fraud amounts!)
                from_acc = random.choice(MERCHANT_ACCOUNTS)
                to_acc = random.choice(NORMAL_ACCOUNTS)
                amount = round(random.uniform(2000, 25000) * fx_scale, 2)
                payment_fmt = random.choice(["Wire", "ACH", "Rebalancing"])
            else:
                # normal consumer transaction
                from_acc = random.choice(NORMAL_ACCOUNTS)
                to_acc = random.choice(NORMAL_ACCOUNTS + MERCHANT_ACCOUNTS)
                amount = round(random.uniform(10, 1200) * fx_scale, 2)
                payment_fmt = random.choice(PAYMENT_FORMATS)

            is_laundering = 0

        # Inject realistic 8% label ambiguity / noise (mimicking imperfect real-world investigative tags)
        if random.random() < 0.08:
            is_laundering = 1 - is_laundering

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

    laundering_count = sum(r[10] for r in rows)
    print(f"Generated {NUM_ROWS} transactions at {OUTPUT_FILE}")
    print(f"Total labeled laundering transactions: {laundering_count} ({laundering_count / NUM_ROWS * 100:.2f}%)")


if __name__ == "__main__":
    generate_sample_data()

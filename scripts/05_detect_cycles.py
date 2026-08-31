import sys
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

# add project root to python path
sys.path.append(str(Path(__file__).resolve().parent.parent))

# pyrefly: ignore [missing-import]
from pyspark.sql import functions as F
from src.features import clean_raw_transactions
from src.spark_utils import get_spark_session


def get_git_commit_hash() -> str:
    """retrieve current git commit hash for audit tracking."""
    try:
        commit_hash = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL
        ).decode("utf-8").strip()
        return commit_hash
    except Exception:
        return "unknown"


def main() -> None:
    # initialize spark session
    spark = get_spark_session("phase-7-cycles")

    project_root = Path(__file__).resolve().parent.parent
    raw_path = project_root / "data" / "raw" / "ibm_aml_sample.csv"
    processed_dir = project_root / "data" / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)
    summary_output_file = processed_dir / "detected_cycles_summary.json"

    print(f"reading transactions from: {raw_path}")

    # load raw dataset and clean schema
    raw_df = spark.read.option("header", "true").option("inferSchema", "true").csv(str(raw_path))
    df = clean_raw_transactions(raw_df)

    # select key fields for self-join cycle detection
    tx1 = df.select(
        F.col("sender_account").alias("acc_a"),
        F.col("receiver_account").alias("acc_b"),
        F.col("amount_paid").alias("amount_1"),
        F.col("timestamp_unix").alias("t1"),
    )

    tx2 = df.select(
        F.col("sender_account").alias("acc_b_2"),
        F.col("receiver_account").alias("acc_c"),
        F.col("amount_paid").alias("amount_2"),
        F.col("timestamp_unix").alias("t2"),
    )

    tx3 = df.select(
        F.col("sender_account").alias("acc_c_3"),
        F.col("receiver_account").alias("acc_a_3"),
        F.col("amount_paid").alias("amount_3"),
        F.col("timestamp_unix").alias("t3"),
    )

    # 24-hour window constraint (86400 seconds)
    max_delay = 86400

    print("running pyspark self-joins to detect short cycles (A -> B -> C -> A)...")

    # join 1: hop A -> B -> C
    hop_1_2 = tx1.join(
        tx2,
        (tx1.acc_b == tx2.acc_b_2) & (tx2.t2 >= tx1.t1) & (tx2.t2 <= tx1.t1 + max_delay),
    )

    # join 2: hop B -> C -> A (closing cycle)
    cycles_df = hop_1_2.join(
        tx3,
        (hop_1_2.acc_c == tx3.acc_c_3)
        & (hop_1_2.acc_a == tx3.acc_a_3)
        & (tx3.t3 >= hop_1_2.t2)
        & (tx3.t3 <= hop_1_2.t2 + max_delay),
    )

    # format output columns
    detected_cycles = cycles_df.select(
        F.col("acc_a").alias("account_A"),
        F.col("acc_b").alias("account_B"),
        F.col("acc_c").alias("account_C"),
        F.col("amount_1"),
        F.col("amount_2"),
        F.col("amount_3"),
        (F.col("t3") - F.col("t1")).alias("total_cycle_duration_seconds"),
    )

    total_detected = detected_cycles.count()
    print(f"\ntotal 3-hop short cycles detected: {total_detected}")

    sample_records = []
    if total_detected > 0:
        print("\n--- sample detected 3-hop money laundering cycles ---")
        detected_cycles.show(10, truncate=False)
        top_20 = detected_cycles.limit(20).collect()
        for row in top_20:
            sample_records.append({
                "account_A": row["account_A"],
                "account_B": row["account_B"],
                "account_C": row["account_C"],
                "amount_1": float(row["amount_1"]),
                "amount_2": float(row["amount_2"]),
                "amount_3": float(row["amount_3"]),
                "duration_seconds": int(row["total_cycle_duration_seconds"]),
            })

    # write summary JSON
    summary_payload = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "git_commit": get_git_commit_hash(),
        "dataset_source": str(raw_path),
        "total_detected_cycles": int(total_detected),
        "sample_cycles": sample_records,
    }

    with open(summary_output_file, "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    print(f"saved cycles detection summary to: {summary_output_file}")

    spark.stop()


if __name__ == "__main__":
    main()

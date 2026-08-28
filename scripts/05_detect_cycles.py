import sys
from pathlib import Path

# add project root to python path
sys.path.append(str(Path(__file__).resolve().parent.parent))

from pyspark.sql import functions as F
from src.features import clean_raw_transactions
from src.spark_utils import get_spark_session


def main() -> None:
    # initialize spark session
    spark = get_spark_session("phase-7-cycles")

    project_root = Path(__file__).resolve().parent.parent
    raw_path = project_root / "data" / "raw" / "ibm_aml_sample.csv"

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

    if total_detected > 0:
        print("\n--- sample detected 3-hop money laundering cycles ---")
        detected_cycles.show(10, truncate=False)

    spark.stop()


if __name__ == "__main__":
    main()

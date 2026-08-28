import sys
from pathlib import Path

# add project root to python path so src imports work smoothly
sys.path.append(str(Path(__file__).resolve().parent.parent))

from pyspark.sql import functions as F
from src.spark_utils import get_spark_session


def main() -> None:
    # initialize spark session
    spark = get_spark_session("phase-0-test")

    print(f"Spark version: {spark.version}")

    # sample raw financial transactions
    sample_data = [
        ("acc_101", "acc_201", 150.0, "2026-08-01 10:00:00", 0),
        ("acc_101", "acc_202", 5200.0, "2026-08-01 10:05:00", 1),
        ("acc_102", "acc_201", 80.0, "2026-08-01 10:10:00", 0),
        ("acc_101", "acc_203", 4500.0, "2026-08-01 10:15:00", 1),
    ]

    schema = [
        "sender_account",
        "receiver_account",
        "amount",
        "timestamp",
        "is_laundering",
    ]

    # create dataframe (transformation - lazy)
    df = spark.createDataFrame(sample_data, schema=schema)

    print("\n--- raw dataframe schema ---")
    df.printSchema()

    # compute account-level metrics (transformation - lazy)
    account_stats = df.groupBy("sender_account").agg(
        F.count("receiver_account").alias("tx_count"),
        F.sum("amount").alias("total_sent"),
        F.max("amount").alias("max_single_tx"),
        F.sum("is_laundering").alias("flagged_tx_count"),
    )

    # execute action to trigger calculation and print table
    print("\n--- account aggregations ---")
    account_stats.show()

    # print partition count
    print(f"partition count: {account_stats.rdd.getNumPartitions()}")

    # stop spark session
    spark.stop()


if __name__ == "__main__":
    main()

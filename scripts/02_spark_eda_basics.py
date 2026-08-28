import sys
from pathlib import Path

# add project root to python path so src imports work smoothly
sys.path.append(str(Path(__file__).resolve().parent.parent))

from pyspark.sql import functions as F
from src.spark_utils import get_spark_session


def main() -> None:
    # initialize spark session
    spark = get_spark_session("phase-0-eda")

    # path to raw sample csv
    data_path = Path(__file__).resolve().parent.parent / "data" / "raw" / "ibm_aml_sample.csv"

    print(f"loading raw csv from: {data_path}")

    # load csv with header and schema inference
    # lazy transformation: spark creates a execution plan, doesn't read entire file yet
    raw_df = spark.read.option("header", "true").option("inferSchema", "true").csv(str(data_path))

    print("\n--- inferred csv schema ---")
    raw_df.printSchema()

    # standardize column names for clean python access
    # lazy transformation: returns a new logical plan dataframe
    clean_df = (
        raw_df.withColumnRenamed("Timestamp", "timestamp")
        .withColumnRenamed("From Bank", "from_bank")
        .withColumnRenamed("Account", "sender_account")
        .withColumnRenamed("To Bank", "to_bank")
        .withColumnRenamed("Account.1", "receiver_account")
        .withColumnRenamed("Amount Received", "amount_received")
        .withColumnRenamed("Receiving Currency", "receiving_currency")
        .withColumnRenamed("Amount Paid", "amount_paid")
        .withColumnRenamed("Payment Currency", "payment_currency")
        .withColumnRenamed("Payment Format", "payment_format")
        .withColumnRenamed("Is Laundering", "is_laundering")
    )

    # action: count total rows in file
    total_rows = clean_df.count()
    print(f"\ntotal transactions loaded: {total_rows}")

    # action: calculate class distribution (is_laundering)
    print("\n--- class distribution (is_laundering) ---")
    clean_df.groupBy("is_laundering").agg(
        F.count("*").alias("tx_count"),
        F.round((F.count("*") / total_rows) * 100, 2).alias("percentage"),
    ).show()

    # action: top 5 sender accounts by total amount transferred
    print("\n--- top 5 sender accounts by total amount ---")
    top_senders = (
        clean_df.groupBy("sender_account")
        .agg(
            F.count("*").alias("total_txs"),
            F.round(F.sum("amount_paid"), 2).alias("total_amount_sent"),
            F.sum("is_laundering").alias("laundering_txs"),
        )
        .orderBy(F.col("total_amount_sent").desc())
        .limit(5)
    )

    top_senders.show()

    # stop spark session cleanly
    spark.stop()


if __name__ == "__main__":
    main()

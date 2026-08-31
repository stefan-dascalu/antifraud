import sys
import argparse
from pathlib import Path

# add project root to python path
sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.features import (
    clean_raw_transactions,
    compute_account_behavioral_features,
    tag_graph_cycle_features,
)
from src.spark_utils import get_spark_session


def main() -> None:
    parser = argparse.ArgumentParser(description="PySpark Feature Engineering Pipeline")
    parser.add_argument(
        "--input_path",
        type=str,
        default=None,
        help="path to input csv file (local path or gs:// bucket path)",
    )
    parser.add_argument(
        "--output_path",
        type=str,
        default=None,
        help="path to output parquet store (local path or gs:// bucket path)",
    )
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    raw_path = args.input_path or str(project_root / "data" / "raw" / "ibm_aml_sample.csv")
    processed_dir = args.output_path or str(project_root / "data" / "processed" / "features.parquet")

    print(f"[PYSPARK INGESTION] reading transactions from: {raw_path}")

    # initialize spark session
    spark = get_spark_session("phase-3-features")

    # load raw dataset
    raw_df = spark.read.option("header", "true").option("inferSchema", "true").csv(raw_path)

    # 1. clean schema, parse timestamps, and apply FX currency conversion
    print("standardizing schema, parsing timestamps, and applying FX currency conversion...")
    clean_df = clean_raw_transactions(raw_df)

    # 2. compute account-level behavioral rolling window features
    print("computing rolling behavioral features using spark window functions...")
    behavioral_df = compute_account_behavioral_features(clean_df)

    # 3. detect 3-hop graph cycles within 24h and tag is_in_cycle feature
    print("computing 3-hop graph cycle self-joins and tagging is_in_cycle feature...")
    featured_df = tag_graph_cycle_features(behavioral_df, max_window_seconds=86400)

    print("\n--- feature dataframe schema ---")
    featured_df.printSchema()

    # inspect sample feature records
    print("\n--- sample engineered feature records ---")
    featured_df.select(
        "timestamp",
        "sender_account",
        "receiver_account",
        "amount_paid_usd",
        "sender_tx_count_1h",
        "sender_tx_count_24h",
        "in_out_ratio_24h",
        "is_in_cycle",
        "is_laundering",
    ).show(10, truncate=False)

    # save engineered features to parquet format (works locally or directly to gs://)
    print(f"[PYSPARK EXPORT] writing engineered features to parquet at: {processed_dir}")
    (
        featured_df.write.mode("overwrite")
        .option("compression", "snappy")
        .parquet(processed_dir)
    )

    print("[SUCCESS] Feature engineering and graph cycle tagging completed successfully.")


if __name__ == "__main__":
    main()

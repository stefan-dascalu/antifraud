from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.sql.window import Window


def validate_raw_transactions(df: DataFrame) -> bool:
    """validate raw transaction log schema, data types, and non-negative constraints."""
    required_cols = ["Timestamp", "Account", "Account.1", "Amount Paid", "Amount Received"]
    df_cols = set(df.columns)
    
    # check schema completeness
    missing_cols = [c for c in required_cols if c not in df_cols]
    if missing_cols:
        raise ValueError(f"[DATA VALIDATION ERROR] Missing required transaction columns: {missing_cols}")

    # check for negative payment amounts
    negative_amounts = df.filter(F.col("`Amount Paid`") < 0).count()
    if negative_amounts > 0:
        raise ValueError(f"[DATA VALIDATION ERROR] Found {negative_amounts} records with negative 'Amount Paid'.")

    # check for null accounts or timestamps (use backticks for column names with dots)
    null_records = df.filter(
        F.col("`Timestamp`").isNull() | F.col("`Account`").isNull() | F.col("`Account.1`").isNull()
    ).count()
    if null_records > 0:
        raise ValueError(f"[DATA VALIDATION ERROR] Found {null_records} records with null account/timestamp keys.")

    print("[DATA VALIDATION PASSED] Raw dataset schema and integrity constraints verified successfully.")
    return True


def clean_raw_transactions(df: DataFrame) -> DataFrame:
    """standardize column names and parse data types."""
    # rename raw ibm aml columns to snake_case
    clean_df = (
        df.withColumnRenamed("Timestamp", "timestamp")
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

    # convert string timestamp to spark timestamp type (format: YYYY/MM/DD HH:mm)
    clean_df = clean_df.withColumn(
        "timestamp", F.to_timestamp(F.col("timestamp"), "yyyy/MM/dd HH:mm")
    )

    # convert timestamp to unix epoch seconds for time-window calculations
    clean_df = clean_df.withColumn("timestamp_unix", F.col("timestamp").cast("long"))

    return clean_df


def compute_account_behavioral_features(df: DataFrame) -> DataFrame:
    """build graph-like behavioral features using spark window functions."""
    # define time-window specifications (in seconds)
    seconds_in_1h = 3600
    seconds_in_24h = 86400

    # window 1: rolling 1 hour window per sender account ordered by time
    window_sender_1h = (
        Window.partitionBy("sender_account")
        .orderBy("timestamp_unix")
        .rangeBetween(-seconds_in_1h, 0)
    )

    # window 2: rolling 24 hour window per sender account ordered by time
    window_sender_24h = (
        Window.partitionBy("sender_account")
        .orderBy("timestamp_unix")
        .rangeBetween(-seconds_in_24h, 0)
    )

    # window 3: rolling 24 hour window for receiver account
    window_receiver_24h = (
        Window.partitionBy("receiver_account")
        .orderBy("timestamp_unix")
        .rangeBetween(-seconds_in_24h, 0)
    )

    # compute rolling velocity features
    feature_df = df.withColumn(
        "sender_tx_count_1h", F.count("sender_account").over(window_sender_1h)
    ).withColumn(
        "sender_tx_count_24h", F.count("sender_account").over(window_sender_24h)
    ).withColumn(
        "sender_amount_sum_24h", F.sum("amount_paid").over(window_sender_24h)
    ).withColumn(
        "receiver_amount_sum_24h", F.sum("amount_received").over(window_receiver_24h)
    )

    # calculate in/out ratio (total received / total paid, capped to prevent division by zero)
    feature_df = feature_df.withColumn(
        "in_out_ratio_24h",
        F.round(
            F.col("receiver_amount_sum_24h")
            / F.when(F.col("sender_amount_sum_24h") == 0, 0.01).otherwise(
                F.col("sender_amount_sum_24h")
            ),
            4,
        ),
    )

    return feature_df

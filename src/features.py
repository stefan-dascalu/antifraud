from typing import Dict, Optional
from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.sql.window import Window

# standard foreign exchange rates to base currency (USD)
FX_RATES_TO_USD: Dict[str, float] = {
    "US Dollar": 1.0,
    "USD": 1.0,
    "Euro": 1.08,
    "EUR": 1.08,
    "UK Pound": 1.28,
    "GBP": 1.28,
    "Yen": 0.0067,
    "JPY": 0.0067,
    "Canadian Dollar": 0.74,
    "CAD": 0.74,
    "Australian Dollar": 0.65,
    "AUD": 0.65,
    "Swiss Franc": 1.13,
    "CHF": 1.13,
    "Mexican Peso": 0.058,
    "MXN": 0.058,
    "Brazilian Real": 0.20,
    "BRL": 0.20,
}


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
    """standardize column names, parse data types, and apply FX currency normalization."""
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

    # convert string timestamp to spark timestamp type
    clean_df = clean_df.withColumn(
        "timestamp",
        F.coalesce(
            F.to_timestamp(F.col("timestamp"), "yyyy/MM/dd HH:mm"),
            F.to_timestamp(F.col("timestamp"), "yyyy-MM-dd HH:mm:ss"),
            F.to_timestamp(F.col("timestamp")),
        ),
    )

    # convert timestamp to unix epoch seconds for time-window calculations
    clean_df = clean_df.withColumn("timestamp_unix", F.col("timestamp").cast("long"))

    # FX currency normalization to USD
    fx_map_expr = F.create_map([F.lit(x) for x in sum([[k, v] for k, v in FX_RATES_TO_USD.items()], [])])

    clean_df = clean_df.withColumn(
        "payment_fx_rate",
        F.coalesce(fx_map_expr[F.col("payment_currency")], F.lit(1.0)),
    ).withColumn(
        "receiving_fx_rate",
        F.coalesce(fx_map_expr[F.col("receiving_currency")], F.lit(1.0)),
    )

    # normalized USD amounts for homogenous cross-currency aggregation
    clean_df = clean_df.withColumn(
        "amount_paid_usd",
        F.round(F.col("amount_paid") * F.col("payment_fx_rate"), 2),
    ).withColumn(
        "amount_received_usd",
        F.round(F.col("amount_received") * F.col("receiving_fx_rate"), 2),
    )

    return clean_df


def compute_account_behavioral_features(df: DataFrame) -> DataFrame:
    """build entity-level behavioral and ego-network features using backward-looking Spark window functions."""
    seconds_in_1h = 3600
    seconds_in_24h = 86400

    amt_paid_col = "amount_paid_usd" if "amount_paid_usd" in df.columns else "amount_paid"
    amt_recv_col = "amount_received_usd" if "amount_received_usd" in df.columns else "amount_received"

    # window 1: rolling 1 hour window per sender account ordered by time (backward-looking: -3600 to 0)
    window_sender_1h = (
        Window.partitionBy("sender_account")
        .orderBy("timestamp_unix")
        .rangeBetween(-seconds_in_1h, 0)
    )

    # window 2: rolling 24 hour window per sender account (outbound ego-network)
    window_sender_24h = (
        Window.partitionBy("sender_account")
        .orderBy("timestamp_unix")
        .rangeBetween(-seconds_in_24h, 0)
    )

    # window 3: rolling 24 hour window for receiver account (inbound ego-network)
    window_receiver_24h = (
        Window.partitionBy("receiver_account")
        .orderBy("timestamp_unix")
        .rangeBetween(-seconds_in_24h, 0)
    )

    # compute rolling velocity, volume aggregations, and structural graph metrics
    feature_df = (
        df.withColumn("sender_tx_count_1h", F.count("sender_account").over(window_sender_1h))
        .withColumn("sender_tx_count_24h", F.count("sender_account").over(window_sender_24h))
        .withColumn("sender_amount_sum_24h", F.round(F.sum(amt_paid_col).over(window_sender_24h), 2))
        .withColumn("receiver_amount_sum_24h", F.round(F.sum(amt_recv_col).over(window_receiver_24h), 2))
        .withColumn("degree_out", F.count("sender_account").over(window_sender_24h))
        .withColumn("degree_in", F.count("receiver_account").over(window_receiver_24h))
        .withColumn("fan_out_count", F.size(F.collect_set("receiver_account").over(window_sender_24h)))
        .withColumn("fan_in_count", F.size(F.collect_set("sender_account").over(window_receiver_24h)))
    )

    # calculate pass-through in/out ratio (mule account velocity signal)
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

    # calculate scatter-gather flag (1-to-many rapid fan-out or many-to-1 rapid fan-in)
    feature_df = feature_df.withColumn(
        "scatter_gather_flag",
        F.when((F.col("fan_out_count") >= 3) | (F.col("fan_in_count") >= 3), F.lit(1)).otherwise(F.lit(0)),
    )

    return feature_df


def tag_graph_structural_features(df: DataFrame) -> DataFrame:
    """convenience wrapper ensuring all structural graph features (fan-in/out, degrees, scatter-gather) are tagged."""
    if "fan_in_count" not in df.columns or "scatter_gather_flag" not in df.columns:
        return compute_account_behavioral_features(df)
    return df


def tag_graph_cycle_features(df: DataFrame, max_window_seconds: int = 86400) -> DataFrame:
    """detect 3-hop directed cycles (A -> B -> C -> A) within max_window_seconds and tag transactions with is_in_cycle."""
    # select minimal projections for self-join
    t1 = df.select(
        F.col("sender_account").alias("a1"),
        F.col("receiver_account").alias("b1"),
        F.col("timestamp_unix").alias("t1"),
    )

    t2 = df.select(
        F.col("sender_account").alias("b2"),
        F.col("receiver_account").alias("c2"),
        F.col("timestamp_unix").alias("t2"),
    )

    t3 = df.select(
        F.col("sender_account").alias("c3"),
        F.col("receiver_account").alias("a3"),
        F.col("timestamp_unix").alias("t3"),
    )

    # join 1: A -> B and B -> C where t2 >= t1 and (t2 - t1) <= max_window_seconds
    hop1_2 = t1.join(
        t2,
        (t1.b1 == t2.b2)
        & (t2.t2 >= t1.t1)
        & ((t2.t2 - t1.t1) <= max_window_seconds)
        & (t1.a1 != t2.c2),  # distinct nodes
    )

    # join 2: (A -> B -> C) and (C -> A) where t3 >= t2 and (t3 - t1) <= max_window_seconds
    cycles = hop1_2.join(
        t3,
        (hop1_2.c2 == t3.c3)
        & (t3.a3 == hop1_2.a1)
        & (t3.t3 >= hop1_2.t2)
        & ((t3.t3 - hop1_2.t1) <= max_window_seconds),
    )

    # extract exact transaction triplets participating in cycles
    cycle_edges = (
        cycles.select(
            F.col("a1").alias("s_acc"),
            F.col("b1").alias("r_acc"),
            F.col("t1").alias("t_unix"),
        )
        .union(
            cycles.select(
                F.col("b2").alias("s_acc"),
                F.col("c2").alias("r_acc"),
                F.col("t2").alias("t_unix"),
            )
        )
        .union(
            cycles.select(
                F.col("c3").alias("s_acc"),
                F.col("a3").alias("r_acc"),
                F.col("t3").alias("t_unix"),
            )
        )
        .distinct()
        .withColumn("is_in_cycle", F.lit(1))
    )

    # tag main dataframe on exact transaction edge match
    tagged_df = (
        df.join(
            cycle_edges,
            (df.sender_account == cycle_edges.s_acc)
            & (df.receiver_account == cycle_edges.r_acc)
            & (df.timestamp_unix == cycle_edges.t_unix),
            how="left",
        )
        .drop("s_acc", "r_acc", "t_unix")
        .withColumn(
            "is_in_cycle",
            F.coalesce(F.col("is_in_cycle"), F.lit(0)),
        )
    )

    return tagged_df

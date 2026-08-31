import sys
from pathlib import Path
import pytest

# add project root to python path
sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.spark_utils import get_spark_session
from src.features import (
    validate_raw_transactions,
    clean_raw_transactions,
    compute_account_behavioral_features,
    tag_graph_structural_features,
    tag_graph_cycle_features,
)


@pytest.fixture(scope="module")
def spark():
    """fixture providing a shared local spark session for testing."""
    session = get_spark_session("test-features")
    yield session
    session.stop()


def test_validate_raw_transactions_success(spark):
    """verify data validation passes on valid transaction schema."""
    data = [("2026/01/01 10:00", 10, "ACC_1", 20, "ACC_2", 100.0, "USD", 100.0, "USD", "Wire", 0)]
    schema = [
        "Timestamp", "From Bank", "Account", "To Bank", "Account.1",
        "Amount Received", "Receiving Currency", "Amount Paid",
        "Payment Currency", "Payment Format", "Is Laundering"
    ]
    raw_df = spark.createDataFrame(data, schema=schema)
    assert validate_raw_transactions(raw_df) is True


def test_validate_raw_transactions_negative_amount_error(spark):
    """verify data validation fails when negative amounts exist."""
    data = [("2026/01/01 10:00", 10, "ACC_1", 20, "ACC_2", -50.0, "USD", -50.0, "USD", "Wire", 0)]
    schema = [
        "Timestamp", "From Bank", "Account", "To Bank", "Account.1",
        "Amount Received", "Receiving Currency", "Amount Paid",
        "Payment Currency", "Payment Format", "Is Laundering"
    ]
    raw_df = spark.createDataFrame(data, schema=schema)
    with pytest.raises(ValueError, match="negative 'Amount Paid'"):
        validate_raw_transactions(raw_df)


def test_clean_raw_transactions_and_fx_conversion(spark):
    """verify raw columns are cleaned, timestamps converted, and FX normalization applied."""
    data = [
        ("2026/01/01 10:00", 10, "ACC_1", 20, "ACC_2", 1000.0, "Euro", 1000.0, "Euro", "Wire", 0),
        ("2026/01/01 10:30", 10, "ACC_1", 20, "ACC_3", 10000.0, "Yen", 10000.0, "Yen", "Wire", 0),
    ]
    schema = [
        "Timestamp", "From Bank", "Account", "To Bank", "Account.1",
        "Amount Received", "Receiving Currency", "Amount Paid",
        "Payment Currency", "Payment Format", "Is Laundering"
    ]

    raw_df = spark.createDataFrame(data, schema=schema)
    clean_df = clean_raw_transactions(raw_df)

    expected_cols = ["timestamp", "from_bank", "sender_account", "to_bank", "receiver_account", "amount_paid_usd", "is_laundering"]
    for col in expected_cols:
        assert col in clean_df.columns

    rows = clean_df.collect()
    # Euro: 1000 * 1.08 = 1080.0 USD
    assert rows[0]["amount_paid_usd"] == 1080.0
    # Yen: 10000 * 0.0067 = 67.0 USD
    assert rows[1]["amount_paid_usd"] == 67.0


def test_compute_account_behavioral_and_graph_features(spark):
    """verify rolling window features, structural graph counts, and scatter_gather_flag."""
    data = [
        ("2026/01/01 10:00", 10, "ACC_1", 20, "ACC_2", 500.0, "USD", 500.0, "USD", "Wire", 0),
        ("2026/01/01 10:30", 10, "ACC_1", 20, "ACC_3", 500.0, "USD", 500.0, "USD", "Wire", 1),
        ("2026/01/01 10:45", 10, "ACC_1", 20, "ACC_4", 500.0, "USD", 500.0, "USD", "Wire", 1),
        ("2026/01/01 11:00", 20, "ACC_2", 10, "ACC_1", 1000.0, "USD", 1000.0, "USD", "Wire", 0),
    ]
    schema = [
        "Timestamp", "From Bank", "Account", "To Bank", "Account.1",
        "Amount Received", "Receiving Currency", "Amount Paid",
        "Payment Currency", "Payment Format", "Is Laundering"
    ]

    raw_df = spark.createDataFrame(data, schema=schema)
    clean_df = clean_raw_transactions(raw_df)
    featured_df = compute_account_behavioral_features(clean_df)

    expected_graph_cols = ["fan_in_count", "fan_out_count", "degree_in", "degree_out", "scatter_gather_flag"]
    for c in expected_graph_cols:
        assert c in featured_df.columns

    rows = featured_df.sort("timestamp_unix").collect()

    # ACC_1 at 10:45 has sent to ACC_2, ACC_3, ACC_4 -> fan_out_count = 3, scatter_gather_flag = 1
    acc1_row3 = rows[2]
    assert acc1_row3["fan_out_count"] == 3
    assert acc1_row3["degree_out"] == 3
    assert acc1_row3["scatter_gather_flag"] == 1


def test_tag_graph_cycle_features(spark):
    """verify 3-hop cyclic transactions (A -> B -> C -> A) are accurately tagged with is_in_cycle=1."""
    data = [
        ("2026/01/01 10:00", 10, "ACC_A", 20, "ACC_B", 500.0, "USD", 500.0, "USD", "Wire", 1),
        ("2026/01/01 12:00", 20, "ACC_B", 30, "ACC_C", 480.0, "USD", 480.0, "USD", "Wire", 1),
        ("2026/01/01 14:00", 30, "ACC_C", 10, "ACC_A", 470.0, "USD", 470.0, "USD", "Wire", 1),
        ("2026/01/01 15:00", 40, "ACC_X", 50, "ACC_Y", 100.0, "USD", 100.0, "USD", "Wire", 0),
    ]
    schema = [
        "Timestamp", "From Bank", "Account", "To Bank", "Account.1",
        "Amount Received", "Receiving Currency", "Amount Paid",
        "Payment Currency", "Payment Format", "Is Laundering"
    ]

    raw_df = spark.createDataFrame(data, schema=schema)
    clean_df = clean_raw_transactions(raw_df)
    cycle_tagged_df = tag_graph_cycle_features(clean_df, max_window_seconds=86400)

    rows = cycle_tagged_df.collect()
    cycle_map = {f"{r['sender_account']}->{r['receiver_account']}": r["is_in_cycle"] for r in rows}

    assert cycle_map["ACC_A->ACC_B"] == 1
    assert cycle_map["ACC_B->ACC_C"] == 1
    assert cycle_map["ACC_C->ACC_A"] == 1
    assert cycle_map["ACC_X->ACC_Y"] == 0

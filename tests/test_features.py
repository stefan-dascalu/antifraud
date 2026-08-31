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


def test_compute_account_behavioral_features(spark):
    """verify rolling window features and controlled in_out_ratio calculation."""
    data = [
        ("2026/01/01 10:00", 10, "ACC_1", 20, "ACC_2", 500.0, "USD", 500.0, "USD", "Wire", 0),
        ("2026/01/01 10:30", 10, "ACC_1", 20, "ACC_3", 500.0, "USD", 500.0, "USD", "Wire", 1),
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

    rows = featured_df.sort("timestamp_unix").collect()

    # check tx count for ACC_1 in 1h window
    assert rows[0]["sender_tx_count_1h"] == 1
    assert rows[1]["sender_tx_count_1h"] == 2

    # verify in_out_ratio_24h for ACC_1 at timestamp 11:00 (received 1000.0 / sent 1000.0 = 1.0)
    acc1_row = [r for r in rows if r["receiver_account"] == "ACC_1"][0]
    assert acc1_row["in_out_ratio_24h"] == 1.0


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

    rows = cycle_tagged_df.sort("timestamp_unix").collect()

    # ACC_A -> ACC_B, ACC_B -> ACC_C, ACC_C -> ACC_A are all in cycle
    assert rows[0]["is_in_cycle"] == 1
    assert rows[1]["is_in_cycle"] == 1
    assert rows[2]["is_in_cycle"] == 1
    # ACC_X -> ACC_Y is not in cycle
    assert rows[3]["is_in_cycle"] == 0

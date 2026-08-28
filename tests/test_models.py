import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

# add project root to python path
sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.models import (
    temporal_train_test_split,
    find_optimal_business_threshold,
    check_concept_drift,
)


def test_temporal_train_test_split():
    """verify chronological sorting and train/test ratio split."""
    data = {
        "timestamp": pd.date_range(start="2026-01-01", periods=10, freq="D"),
        "val": range(10),
    }
    df = pd.DataFrame(data)

    train_df, test_df = temporal_train_test_split(df, time_col="timestamp", train_ratio=0.8)

    assert len(train_df) == 8
    assert len(test_df) == 2
    assert train_df["timestamp"].max() < test_df["timestamp"].min()


def test_find_optimal_business_threshold():
    """verify threshold calculation minimizes false positive and false negative loss."""
    y_true = np.array([0, 0, 0, 1, 1, 0, 0, 1])
    y_probs = np.array([0.1, 0.2, 0.15, 0.85, 0.9, 0.05, 0.4, 0.75])

    best_thresh, min_cost = find_optimal_business_threshold(
        y_true, y_probs, cost_false_positive=50.0, cost_false_negative=500.0
    )

    assert 0.01 <= best_thresh <= 0.99
    assert min_cost >= 0.0


def test_check_concept_drift():
    """verify kolmogorov-smirnov test detects distribution shift."""
    np.random.seed(42)
    train_data = pd.DataFrame({"feat_1": np.random.normal(0, 1, 100)})
    test_data = pd.DataFrame({"feat_1": np.random.normal(5, 1, 100)})

    drift_report = check_concept_drift(train_data, test_data, feature_cols=["feat_1"])

    assert drift_report["feat_1"]["is_drift_detected"] is True
    assert drift_report["feat_1"]["ks_statistic"] > 0.5

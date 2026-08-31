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
    train_baselines_with_cv,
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
    """verify threshold calculation minimizes loss and provides operational workload metrics."""
    y_true = np.array([0, 0, 0, 1, 1, 0, 0, 1])
    y_probs = np.array([0.1, 0.2, 0.15, 0.85, 0.9, 0.05, 0.4, 0.75])

    stats = find_optimal_business_threshold(
        y_true, y_probs, cost_false_positive=50.0, cost_false_negative=500.0, daily_tx_volume_estimate=10_000
    )

    assert 0.01 <= stats["optimal_threshold"] <= 0.99
    assert stats["min_business_loss"] >= 0.0
    assert "alert_rate_pct" in stats
    assert "estimated_daily_alerts_per_100k" in stats
    assert "estimated_analysts_fte" in stats
    assert len(stats["cost_sensitivity_sweep"]) == 4


def test_check_concept_drift_multiple_testing():
    """verify kolmogorov-smirnov test with bonferroni and FDR multiple-testing correction."""
    np.random.seed(42)
    train_data = pd.DataFrame({
        "drifted_feat": np.random.normal(0, 1, 200),
        "stable_feat": np.random.normal(0, 1, 200),
    })
    test_data = pd.DataFrame({
        "drifted_feat": np.random.normal(5, 1, 200),
        "stable_feat": np.random.normal(0, 1, 200),
    })

    drift_report = check_concept_drift(train_data, test_data, feature_cols=["drifted_feat", "stable_feat"])

    assert drift_report["drifted_feat"]["is_drift_detected"] is True
    assert drift_report["drifted_feat"]["ks_statistic"] > 0.5
    assert drift_report["stable_feat"]["is_drift_detected"] is False

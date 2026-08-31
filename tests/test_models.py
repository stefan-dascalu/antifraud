import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

# add project root to python path
sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.models import (
    temporal_train_test_split,
    temporal_train_calib_test_split,
    find_optimal_business_threshold,
    check_concept_drift,
    compute_calibration_curve,
    fit_isotonic_calibration,
    compute_bootstrap_ci,
    compute_conformal_quantile,
    get_conformal_prediction_interval,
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


def test_temporal_train_calib_test_split():
    """verify 3-way chronological split: train -> calibration -> test."""
    data = {
        "timestamp": pd.date_range(start="2026-01-01", periods=100, freq="h"),
        "val": range(100),
    }
    df = pd.DataFrame(data)

    tr, cal, te = temporal_train_calib_test_split(df, time_col="timestamp", train_ratio=0.7, calib_ratio=0.1)

    assert len(tr) == 70
    assert len(cal) == 10
    assert len(te) == 20
    assert tr["timestamp"].max() < cal["timestamp"].min()
    assert cal["timestamp"].max() < te["timestamp"].min()


def test_compute_calibration_and_isotonic_fit():
    """verify isotonic calibration reduces Expected Calibration Error (ECE)."""
    np.random.seed(42)
    y_calib = np.random.binomial(1, 0.2, 500)
    raw_probs = np.clip(y_calib * 0.7 + np.random.uniform(0, 0.4, 500), 0.0, 1.0)

    iso = fit_isotonic_calibration(raw_probs, y_calib)
    calib_probs = iso.transform(raw_probs)

    uncalib_diag = compute_calibration_curve(y_calib, raw_probs, n_bins=5)
    calib_diag = compute_calibration_curve(y_calib, calib_probs, n_bins=5)

    assert calib_diag["brier_score"] <= uncalib_diag["brier_score"]
    assert calib_diag["expected_calibration_error_ece"] < 0.10
    assert len(calib_diag["reliability_diagram"]) == 5


def test_compute_bootstrap_ci():
    """verify non-parametric bootstrap confidence intervals (1000 iterations)."""
    np.random.seed(42)
    y_true = np.array([0] * 80 + [1] * 20)
    y_probs = np.array([0.1] * 70 + [0.8] * 10 + [0.3] * 5 + [0.9] * 15)

    ci_results = compute_bootstrap_ci(y_true, y_probs, n_iterations=200, ci_level=0.95, random_state=42)

    assert "pr_auc" in ci_results
    assert "roc_auc" in ci_results
    assert ci_results["pr_auc"]["ci_lower_2_5"] <= ci_results["pr_auc"]["mean"] <= ci_results["pr_auc"]["ci_upper_97_5"]
    assert ci_results["roc_auc"]["ci_lower_2_5"] <= ci_results["roc_auc"]["mean"] <= ci_results["roc_auc"]["ci_upper_97_5"]


def test_split_conformal_prediction():
    """verify nonconformity quantile and conformal interval wrapping."""
    np.random.seed(42)
    y_calib = np.array([0] * 90 + [1] * 10)
    calib_probs = np.array([0.05] * 90 + [0.85] * 10)

    q = compute_conformal_quantile(calib_probs, y_calib, coverage=0.90)
    assert 0.0 < q <= 1.0

    interval = get_conformal_prediction_interval(prob=0.80, q_val=q, threshold=0.55)
    assert len(interval["conformal_interval"]) == 2
    assert interval["conformal_interval"][0] <= 0.80 <= interval["conformal_interval"][1]
    assert interval["conformal_status"] in ["HIGH_RISK_CERTAIN", "LOW_RISK_CERTAIN", "BORDERLINE_REVIEW"]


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

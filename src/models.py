from typing import Dict, Any, Tuple, List, Optional
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import lightgbm as lgb
import optuna


def temporal_train_test_split(
    df: pd.DataFrame, time_col: str = "timestamp", train_ratio: float = 0.8
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """split dataset chronologically to prevent temporal look-ahead data leakage."""
    df_sorted = df.sort_values(by=time_col).reset_index(drop=True)
    split_idx = int(len(df_sorted) * train_ratio)

    train_df = df_sorted.iloc[:split_idx].copy()
    test_df = df_sorted.iloc[split_idx:].copy()

    return train_df, test_df


def temporal_train_calib_test_split(
    df: pd.DataFrame, time_col: str = "timestamp", train_ratio: float = 0.7, calib_ratio: float = 0.1
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """three-way chronological split: train -> calibration (for isotonic & conformal) -> holdout test."""
    df_sorted = df.sort_values(by=time_col).reset_index(drop=True)
    n = len(df_sorted)
    train_end = int(n * train_ratio)
    calib_end = int(n * (train_ratio + calib_ratio))

    train_df = df_sorted.iloc[:train_end].copy()
    calib_df = df_sorted.iloc[train_end:calib_end].copy()
    test_df = df_sorted.iloc[calib_end:].copy()

    return train_df, calib_df, test_df


def evaluate_model_performance(y_true: np.ndarray, y_probs: np.ndarray) -> Dict[str, float]:
    """calculate key evaluation metrics focused on imbalanced classification."""
    pr_auc = average_precision_score(y_true, y_probs)
    roc_auc = roc_auc_score(y_true, y_probs) if len(np.unique(y_true)) > 1 else 0.5

    return {
        "pr_auc": float(pr_auc),
        "roc_auc": float(roc_auc),
    }


def compute_bootstrap_ci(
    y_true: np.ndarray,
    y_probs: np.ndarray,
    n_iterations: int = 1000,
    ci_level: float = 0.95,
    random_state: int = 42,
) -> Dict[str, Any]:
    """compute non-parametric bootstrap confidence intervals (e.g. 2.5th and 97.5th percentiles) for PR-AUC and ROC-AUC."""
    rng = np.random.RandomState(random_state)
    n_samples = len(y_true)
    pr_scores = []
    roc_scores = []

    alpha_tail = (1.0 - ci_level) / 2.0

    for _ in range(n_iterations):
        indices = rng.randint(0, n_samples, n_samples)
        y_bs = y_true[indices]
        p_bs = y_probs[indices]

        # skip iteration if bootstrap sample contains only 1 class
        if len(np.unique(y_bs)) < 2:
            continue

        pr_scores.append(average_precision_score(y_bs, p_bs))
        roc_scores.append(roc_auc_score(y_bs, p_bs))

    pr_arr = np.array(pr_scores)
    roc_arr = np.array(roc_scores)

    return {
        "n_iterations": int(len(pr_scores)),
        "ci_level": float(ci_level),
        "pr_auc": {
            "mean": round(float(np.mean(pr_arr)), 4),
            "std": round(float(np.std(pr_arr)), 4),
            "ci_lower_2_5": round(float(np.percentile(pr_arr, alpha_tail * 100)), 4),
            "ci_upper_97_5": round(float(np.percentile(pr_arr, (1.0 - alpha_tail) * 100)), 4),
        },
        "roc_auc": {
            "mean": round(float(np.mean(roc_arr)), 4),
            "std": round(float(np.std(roc_arr)), 4),
            "ci_lower_2_5": round(float(np.percentile(roc_arr, alpha_tail * 100)), 4),
            "ci_upper_97_5": round(float(np.percentile(roc_arr, (1.0 - alpha_tail) * 100)), 4),
        },
    }


def compute_calibration_curve(
    y_true: np.ndarray, y_probs: np.ndarray, n_bins: int = 10
) -> Dict[str, Any]:
    """compute reliability diagram bins and Expected Calibration Error (ECE)."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bin_centers = 0.5 * (bins[:-1] + bins[1:])
    bin_assignments = np.digitize(y_probs, bins) - 1
    bin_assignments = np.clip(bin_assignments, 0, n_bins - 1)

    diagram_points = []
    ece = 0.0
    total_samples = len(y_true)

    for b in range(n_bins):
        mask = bin_assignments == b
        count = int(np.sum(mask))
        if count > 0:
            mean_pred = float(np.mean(y_probs[mask]))
            empirical_freq = float(np.mean(y_true[mask]))
            weight = count / total_samples
            ece += weight * abs(empirical_freq - mean_pred)

            diagram_points.append({
                "bin_index": b,
                "bin_range": [round(float(bins[b]), 2), round(float(bins[b + 1]), 2)],
                "mean_predicted_prob": round(mean_pred, 4),
                "empirical_fraction_positive": round(empirical_freq, 4),
                "sample_count": count,
            })
        else:
            diagram_points.append({
                "bin_index": b,
                "bin_range": [round(float(bins[b]), 2), round(float(bins[b + 1]), 2)],
                "mean_predicted_prob": round(float(bin_centers[b]), 4),
                "empirical_fraction_positive": 0.0,
                "sample_count": 0,
            })

    brier = float(brier_score_loss(y_true, y_probs))

    return {
        "brier_score": round(brier, 4),
        "expected_calibration_error_ece": round(float(ece), 4),
        "n_bins": n_bins,
        "reliability_diagram": diagram_points,
    }


def fit_isotonic_calibration(
    raw_calib_probs: np.ndarray, y_calib: np.ndarray
) -> IsotonicRegression:
    """fit non-parametric isotonic regression mapping raw uncalibrated probabilities to empirical frequencies."""
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    iso.fit(raw_calib_probs, y_calib)
    return iso


def compute_conformal_quantile(
    calib_probs: np.ndarray, y_calib: np.ndarray, coverage: float = 0.90
) -> float:
    """compute split conformal prediction nonconformity quantile at specified coverage guarantee (e.g. 90%)."""
    # Nonconformity score = absolute deviation between label and calibrated prediction
    alpha = 1.0 - coverage
    n = len(y_calib)
    scores = np.abs(y_calib - calib_probs)
    # finite-sample adjustment quantile
    p_val = np.ceil((n + 1) * (1.0 - alpha)) / n
    p_val = min(1.0, max(0.0, p_val))
    q_val = float(np.quantile(scores, p_val))
    return q_val


def get_conformal_prediction_interval(
    prob: float, q_val: float, threshold: float = 0.16
) -> Dict[str, Any]:
    """wrap a point probability with a conformal prediction interval and confidence classification."""
    p_low = max(0.0, prob - q_val)
    p_high = min(1.0, prob + q_val)

    if p_low >= threshold:
        status = "HIGH_RISK_CERTAIN"
    elif p_high < threshold:
        status = "LOW_RISK_CERTAIN"
    else:
        status = "BORDERLINE_REVIEW"

    return {
        "calibrated_risk_score": round(float(prob), 4),
        "conformal_interval": [round(float(p_low), 4), round(float(p_high), 4)],
        "coverage_guarantee": 0.90,
        "conformal_status": status,
    }


def train_baselines_with_cv(
    df: pd.DataFrame,
    feature_cols: List[str],
    target_col: str = "is_laundering",
    time_col: str = "timestamp",
    n_splits: int = 5,
) -> Dict[str, Dict[str, float]]:
    """evaluate dummy and logistic regression baselines across expanding-window time-series CV."""
    df_sorted = df.sort_values(by=time_col).reset_index(drop=True)
    X = df_sorted[feature_cols]
    y = df_sorted[target_col]

    tscv = TimeSeriesSplit(n_splits=n_splits)
    dummy_scores = []
    lr_scores = []

    for train_idx, val_idx in tscv.split(X):
        X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]

        if y_tr.sum() == 0 or y_val.sum() == 0:
            continue

        # 1. Dummy
        dummy = DummyClassifier(strategy="prior")
        dummy.fit(X_tr, y_tr)
        d_probs = dummy.predict_proba(X_val)[:, 1]
        dummy_scores.append(average_precision_score(y_val, d_probs))

        # 2. Logistic Regression
        lr = Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)),
        ])
        lr.fit(X_tr, y_tr)
        lr_probs = lr.predict_proba(X_val)[:, 1]
        lr_scores.append(average_precision_score(y_val, lr_probs))

    return {
        "dummy_baseline": {
            "mean_pr_auc": float(np.mean(dummy_scores)) if dummy_scores else 0.0,
            "std_pr_auc": float(np.std(dummy_scores)) if dummy_scores else 0.0,
        },
        "logistic_regression": {
            "mean_pr_auc": float(np.mean(lr_scores)) if lr_scores else 0.0,
            "std_pr_auc": float(np.std(lr_scores)) if lr_scores else 0.0,
        },
    }


def train_baselines(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> Dict[str, Dict[str, float]]:
    """train dummy and logistic regression baselines to establish test-set benchmarks."""
    results = {}

    # 1. dummy baseline (predicts class frequencies)
    dummy = DummyClassifier(strategy="prior")
    dummy.fit(X_train, y_train)
    dummy_probs = dummy.predict_proba(X_test)[:, 1]
    results["dummy_baseline"] = evaluate_model_performance(y_test, dummy_probs)

    # 2. logistic regression baseline with standard scaling and balanced weights
    lr_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42))
    ])
    lr_pipeline.fit(X_train, y_train)
    lr_probs = lr_pipeline.predict_proba(X_test)[:, 1]
    results["logistic_regression"] = evaluate_model_performance(y_test, lr_probs)

    return results


def compare_imbalance_handling(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> Dict[str, Dict[str, float]]:
    """compare scale_pos_weight vs unweighted LightGBM."""
    results = {}

    # method 1: unweighted lightgbm
    model_unweighted = lgb.LGBMClassifier(verbosity=-1, random_state=42)
    model_unweighted.fit(X_train, y_train)
    probs_unweighted = model_unweighted.predict_proba(X_test)[:, 1]
    results["unweighted"] = evaluate_model_performance(y_test, probs_unweighted)

    # method 2: scale_pos_weight (class weighting)
    pos_weight = (len(y_train) - y_train.sum()) / max(y_train.sum(), 1)
    model_weighted = lgb.LGBMClassifier(scale_pos_weight=pos_weight, verbosity=-1, random_state=42)
    model_weighted.fit(X_train, y_train)
    probs_weighted = model_weighted.predict_proba(X_test)[:, 1]
    results["scale_pos_weight"] = evaluate_model_performance(y_test, probs_weighted)

    return results


def run_time_series_cv(
    df: pd.DataFrame,
    feature_cols: List[str],
    target_col: str = "is_laundering",
    time_col: str = "timestamp",
    n_splits: int = 5,
    lgbm_params: Optional[Dict[str, Any]] = None,
) -> Dict[str, float]:
    """run rolling-window time series cross-validation and return mean/std PR-AUC."""
    df_sorted = df.sort_values(by=time_col).reset_index(drop=True)
    X = df_sorted[feature_cols]
    y = df_sorted[target_col]

    tscv = TimeSeriesSplit(n_splits=n_splits)
    pr_scores = []
    roc_scores = []

    params = lgbm_params or {"verbosity": -1, "random_state": 42}

    for train_index, test_index in tscv.split(X):
        X_tr, X_val = X.iloc[train_index], X.iloc[test_index]
        y_tr, y_val = y.iloc[train_index], y.iloc[test_index]

        if y_tr.sum() == 0 or y_val.sum() == 0:
            continue

        model = lgb.LGBMClassifier(**params)
        model.fit(X_tr, y_tr)
        val_probs = model.predict_proba(X_val)[:, 1]
        
        pr_scores.append(average_precision_score(y_val, val_probs))
        if len(np.unique(y_val)) > 1:
            roc_scores.append(roc_auc_score(y_val, val_probs))

    if not pr_scores:
        return {"mean_pr_auc": 0.0, "std_pr_auc": 0.0, "mean_roc_auc": 0.5, "std_roc_auc": 0.0}

    return {
        "mean_pr_auc": float(np.mean(pr_scores)),
        "std_pr_auc": float(np.std(pr_scores)),
        "mean_roc_auc": float(np.mean(roc_scores)) if roc_scores else 0.5,
        "std_roc_auc": float(np.std(roc_scores)) if roc_scores else 0.0,
    }


def check_concept_drift(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: List[str],
    alpha: float = 0.05,
) -> Dict[str, Dict[str, Any]]:
    """evaluate distribution drift between train and test with multiple-testing correction (Bonferroni & Benjamini-Hochberg)."""
    raw_results = []
    num_features = len(feature_cols)
    bonferroni_alpha = alpha / max(num_features, 1)

    for col in feature_cols:
        tr_data = train_df[col].dropna()
        te_data = test_df[col].dropna()
        stat, p_value = stats.ks_2samp(tr_data, te_data)
        raw_results.append({
            "feature": col,
            "ks_statistic": float(stat),
            "p_value": float(p_value),
        })

    # Benjamini-Hochberg FDR correction
    raw_results.sort(key=lambda x: x["p_value"])
    drift_report = {}

    for rank, item in enumerate(raw_results, 1):
        fdr_threshold = (rank / num_features) * alpha
        is_significant_raw = item["p_value"] < alpha
        is_significant_bonferroni = item["p_value"] < bonferroni_alpha
        is_significant_fdr = item["p_value"] <= fdr_threshold

        drift_report[item["feature"]] = {
            "ks_statistic": round(item["ks_statistic"], 4),
            "p_value": round(item["p_value"], 6),
            "is_drift_raw": is_significant_raw,
            "is_drift_bonferroni": is_significant_bonferroni,
            "is_drift_fdr": is_significant_fdr,
            "is_drift_detected": is_significant_bonferroni,
        }

    return drift_report


def optimize_lightgbm(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_trials: int = 25,
) -> Dict[str, Any]:
    """bayesian hyperparameter optimization using Optuna over 3-fold expanding TimeSeries CV."""
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial: optuna.Trial) -> float:
        params = {
            "verbosity": -1,
            "random_state": 42,
            "n_estimators": trial.suggest_int("n_estimators", 50, 200, step=25),
            "num_leaves": trial.suggest_int("num_leaves", 15, 127),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "scale_pos_weight": trial.suggest_float("scale_pos_weight", 1.0, 15.0),
        }

        tscv = TimeSeriesSplit(n_splits=3)
        scores = []

        for tr_idx, val_idx in tscv.split(X_train):
            X_tr, X_val = X_train.iloc[tr_idx], X_train.iloc[val_idx]
            y_tr, y_val = y_train.iloc[tr_idx], y_train.iloc[val_idx]

            if y_tr.sum() == 0 or y_val.sum() == 0:
                continue

            model = lgb.LGBMClassifier(**params)
            model.fit(X_tr, y_tr)
            preds = model.predict_proba(X_val)[:, 1]
            scores.append(average_precision_score(y_val, preds))

        return float(np.mean(scores)) if scores else 0.0

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=n_trials)

    best_params = study.best_params
    best_params["verbosity"] = -1
    best_params["random_state"] = 42

    return best_params


def find_optimal_business_threshold(
    y_true: np.ndarray,
    y_probs: np.ndarray,
    cost_false_positive: float = 50.0,
    cost_false_negative: float = 500.0,
    daily_tx_volume_estimate: int = 100_000,
) -> Dict[str, Any]:
    """find decision threshold minimizing financial business loss and model operational staffing workload."""
    thresholds = np.linspace(0.01, 0.99, 99)
    costs = []
    alert_rates = []

    for t in thresholds:
        preds = (y_probs >= t).astype(int)
        fp = np.sum((y_true == 0) & (preds == 1))
        fn = np.sum((y_true == 1) & (preds == 0))
        loss = fp * cost_false_positive + fn * cost_false_negative
        costs.append(loss)
        alert_rates.append(np.mean(preds))

    min_idx = int(np.argmin(costs))
    optimal_thresh = float(thresholds[min_idx])
    min_loss = float(costs[min_idx])
    opt_alert_rate = float(alert_rates[min_idx])

    estimated_daily_alerts = int(round(opt_alert_rate * daily_tx_volume_estimate))
    estimated_analysts_fte = round((estimated_daily_alerts * 15.0) / (60.0 * 8.0), 1)

    # Cost Sensitivity Sweep across multiple cost ratios
    cost_ratios = [
        {"cost_ratio": "1:5", "fp_cost": 50.0, "fn_cost": 250.0},
        {"cost_ratio": "1:10", "fp_cost": 50.0, "fn_cost": 500.0},
        {"cost_ratio": "1:20", "fp_cost": 50.0, "fn_cost": 1000.0},
        {"cost_ratio": "1:50", "fp_cost": 50.0, "fn_cost": 2500.0},
    ]

    sweep_results = []
    for cr in cost_ratios:
        s_costs = [
            np.sum((y_true == 0) & ((y_probs >= t).astype(int) == 1)) * cr["fp_cost"]
            + np.sum((y_true == 1) & ((y_probs >= t).astype(int) == 0)) * cr["fn_cost"]
            for t in thresholds
        ]
        s_min_idx = int(np.argmin(s_costs))
        sweep_results.append({
            "cost_ratio": cr["cost_ratio"],
            "fp_cost": cr["fp_cost"],
            "fn_cost": cr["fn_cost"],
            "optimal_threshold": round(float(thresholds[s_min_idx]), 2),
            "min_loss": round(float(s_costs[s_min_idx]), 2),
        })

    return {
        "optimal_threshold": round(optimal_thresh, 2),
        "min_business_loss": round(min_loss, 2),
        "alert_rate_pct": round(opt_alert_rate * 100.0, 3),
        "estimated_daily_alerts_per_100k": estimated_daily_alerts,
        "estimated_analysts_fte": estimated_analysts_fte,
        "cost_sensitivity_sweep": sweep_results,
    }

from typing import Dict, Any, Tuple, List, Optional
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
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


def evaluate_model_performance(y_true: np.ndarray, y_probs: np.ndarray) -> Dict[str, float]:
    """calculate key evaluation metrics focused on imbalanced classification."""
    pr_auc = average_precision_score(y_true, y_probs)
    roc_auc = roc_auc_score(y_true, y_probs) if len(np.unique(y_true)) > 1 else 0.5

    return {
        "pr_auc": float(pr_auc),
        "roc_auc": float(roc_auc),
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
            "is_drift_detected": is_significant_bonferroni,  # conservative multiple-testing decision
        }

    return drift_report


def optimize_lightgbm(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_trials: int = 25,
) -> Dict[str, Any]:
    """tune lightgbm hyperparameters using optuna expanding-window time-series CV."""
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    # calculate theoretical imbalance ratio
    imbalance_ratio = max((len(y_train) - y_train.sum()) / max(y_train.sum(), 1), 1.0)
    max_weight = min(max(imbalance_ratio * 1.5, 10.0), 100.0)

    def objective(trial: optuna.Trial) -> float:
        params = {
            "objective": "binary",
            "metric": "binary_logloss",
            "verbosity": -1,
            "boosting_type": "gbdt",
            "random_state": 42,
            "n_estimators": trial.suggest_int("n_estimators", 50, 250, step=25),
            "num_leaves": trial.suggest_int("num_leaves", 15, 127),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.25, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "scale_pos_weight": trial.suggest_float("scale_pos_weight", 1.0, max_weight),
        }

        # 3-fold temporal validation
        tscv = TimeSeriesSplit(n_splits=3)
        scores = []

        for tr_idx, val_idx in tscv.split(X_train):
            X_tr, X_val = X_train.iloc[tr_idx], X_train.iloc[val_idx]
            y_tr, y_val = y_train.iloc[tr_idx], y_train.iloc[val_idx]

            if y_tr.sum() == 0 or y_val.sum() == 0:
                continue

            model = lgb.LGBMClassifier(**params)
            model.fit(X_tr, y_tr)
            val_probs = model.predict_proba(X_val)[:, 1]
            scores.append(average_precision_score(y_val, val_probs))

        return float(np.mean(scores)) if scores else 0.0

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials)

    return study.best_params


def find_optimal_business_threshold(
    y_true: np.ndarray,
    y_probs: np.ndarray,
    cost_false_positive: float = 50.0,
    cost_false_negative: float = 500.0,
    daily_tx_volume_estimate: int = 100_000,
) -> Dict[str, Any]:
    """find threshold that minimizes financial loss and compute operational alert volumes & workload."""
    thresholds = np.linspace(0.01, 0.99, 99)
    best_threshold = 0.5
    min_total_cost = float("inf")
    best_stats = {}

    total_test = len(y_true)

    for t in thresholds:
        preds = (y_probs >= t).astype(int)
        fp = int(np.sum((preds == 1) & (y_true == 0)))
        fn = int(np.sum((preds == 0) & (y_true == 1)))
        tp = int(np.sum((preds == 1) & (y_true == 1)))
        tn = int(np.sum((preds == 0) & (y_true == 0)))

        total_cost = (fp * cost_false_positive) + (fn * cost_false_negative)

        if total_cost < min_total_cost:
            min_total_cost = total_cost
            best_threshold = float(t)
            alert_rate = (tp + fp) / max(total_test, 1)
            estimated_daily_alerts = int(alert_rate * daily_tx_volume_estimate)
            # assume 15 minutes per manual alert review -> 32 alerts per analyst per 8h day
            estimated_fte_required = round(estimated_daily_alerts / 32.0, 1)

            best_stats = {
                "optimal_threshold": round(best_threshold, 2),
                "min_business_loss": round(float(total_cost), 2),
                "true_positives": tp,
                "false_positives": fp,
                "false_negatives": fn,
                "true_negatives": tn,
                "alert_rate_pct": round(alert_rate * 100, 3),
                "estimated_daily_alerts_per_100k": estimated_daily_alerts,
                "estimated_analysts_fte": estimated_fte_required,
            }

    # sensitivity sweep across alternative cost ratios (1:5, 1:10, 1:20, 1:50)
    sensitivity_ratios = [
        {"ratio": "1:5", "fp_cost": 50.0, "fn_cost": 250.0},
        {"ratio": "1:10", "fp_cost": 50.0, "fn_cost": 500.0},
        {"ratio": "1:20", "fp_cost": 50.0, "fn_cost": 1000.0},
        {"ratio": "1:50", "fp_cost": 50.0, "fn_cost": 2500.0},
    ]

    sensitivity_sweep = []
    for sr in sensitivity_ratios:
        opt_t = 0.5
        min_c = float("inf")
        for t in thresholds:
            preds = (y_probs >= t).astype(int)
            fp = np.sum((preds == 1) & (y_true == 0))
            fn = np.sum((preds == 0) & (y_true == 1))
            c = (fp * sr["fp_cost"]) + (fn * sr["fn_cost"])
            if c < min_c:
                min_c = c
                opt_t = float(t)
        sensitivity_sweep.append({
            "cost_ratio": sr["ratio"],
            "fp_cost": sr["fp_cost"],
            "fn_cost": sr["fn_cost"],
            "optimal_threshold": round(opt_t, 2),
            "min_loss": round(float(min_c), 2),
        })

    best_stats["cost_sensitivity_sweep"] = sensitivity_sweep
    return best_stats

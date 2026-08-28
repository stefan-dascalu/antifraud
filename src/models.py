from typing import Dict, Any, Tuple, List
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


def train_baselines(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> Dict[str, Dict[str, float]]:
    """train dummy and logistic regression baselines to establish benchmarks."""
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
    """compare scale_pos_weight vs unweighted vs random oversampling."""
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
) -> Dict[str, float]:
    """run rolling-window time series cross-validation and return mean/std PR-AUC."""
    df_sorted = df.sort_values(by=time_col).reset_index(drop=True)
    X = df_sorted[feature_cols]
    y = df_sorted[target_col]

    tscv = TimeSeriesSplit(n_splits=n_splits)
    pr_scores = []

    for train_index, test_index in tscv.split(X):
        X_tr, X_val = X.iloc[train_index], X.iloc[test_index]
        y_tr, y_val = y.iloc[train_index], y.iloc[test_index]

        if y_tr.sum() == 0 or y_val.sum() == 0:
            continue

        model = lgb.LGBMClassifier(verbosity=-1, random_state=42)
        model.fit(X_tr, y_tr)
        val_probs = model.predict_proba(X_val)[:, 1]
        score = average_precision_score(y_val, val_probs)
        pr_scores.append(score)

    if not pr_scores:
        return {"mean_pr_auc": 0.0, "std_pr_auc": 0.0}

    return {
        "mean_pr_auc": float(np.mean(pr_scores)),
        "std_pr_auc": float(np.std(pr_scores)),
    }



def check_concept_drift(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: List[str],
) -> Dict[str, Dict[str, float]]:
    """evaluate feature distribution drift between train and test using Kolmogorov-Smirnov test."""
    drift_results = {}
    for col in feature_cols:
        stat, p_value = stats.ks_2samp(train_df[col].dropna(), test_df[col].dropna())
        drift_results[col] = {
            "ks_statistic": float(stat),
            "p_value": float(p_value),
            "is_drift_detected": bool(p_value < 0.05),
        }
    return drift_results


def optimize_lightgbm(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_trials: int = 15,
) -> Dict[str, Any]:
    """tune lightgbm hyperparameters using optuna cross-validation."""
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial: optuna.Trial) -> float:
        params = {
            "objective": "binary",
            "metric": "binary_logloss",
            "verbosity": -1,
            "boosting_type": "gbdt",
            "random_state": 42,
            "n_estimators": trial.suggest_int("n_estimators", 30, 150),
            "num_leaves": trial.suggest_int("num_leaves", 15, 63),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "scale_pos_weight": trial.suggest_float("scale_pos_weight", 1.0, 10.0),
        }

        split_point = int(len(X_train) * 0.75)
        X_tr, X_val = X_train.iloc[:split_point], X_train.iloc[split_point:]
        y_tr, y_val = y_train.iloc[:split_point], y_train.iloc[split_point:]

        model = lgb.LGBMClassifier(**params)
        model.fit(X_tr, y_tr)

        val_probs = model.predict_proba(X_val)[:, 1]
        score = average_precision_score(y_val, val_probs)
        return float(score)

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials)

    return study.best_params


def find_optimal_business_threshold(
    y_true: np.ndarray,
    y_probs: np.ndarray,
    cost_false_positive: float = 50.0,
    cost_false_negative: float = 500.0,
) -> Tuple[float, float]:
    """find decision threshold that minimizes estimated financial business loss."""
    thresholds = np.linspace(0.01, 0.99, 99)
    best_threshold = 0.5
    min_total_cost = float("inf")

    for t in thresholds:
        preds = (y_probs >= t).astype(int)
        fp = np.sum((preds == 1) & (y_true == 0))
        fn = np.sum((preds == 0) & (y_true == 1))

        total_cost = (fp * cost_false_positive) + (fn * cost_false_negative)

        if total_cost < min_total_cost:
            min_total_cost = total_cost
            best_threshold = float(t)

    return best_threshold, min_total_cost

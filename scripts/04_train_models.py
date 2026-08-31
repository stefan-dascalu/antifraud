import sys
import json
import pickle
import subprocess
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd
import numpy as np
import shap
import lightgbm as lgb
import mlflow
import mlflow.lightgbm

# add project root to python path
sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.models import (
    temporal_train_test_split,
    train_baselines,
    compare_imbalance_handling,
    run_time_series_cv,
    check_concept_drift,
    optimize_lightgbm,
    evaluate_model_performance,
    find_optimal_business_threshold,
)


def get_git_commit_hash() -> str:
    """retrieve current git commit hash for audit tracking."""
    try:
        commit_hash = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL
        ).decode("utf-8").strip()
        return commit_hash
    except Exception:
        return "unknown"


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    real_data_path = project_root / "data" / "raw" / "HI-Small_Trans.csv"
    sample_data_path = project_root / "data" / "processed" / "features.parquet"
    models_dir = project_root / "data" / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    model_output_file = models_dir / "lightgbm_model.pkl"

    # initialize mlflow experiment tracking
    mlflow.set_experiment("AML_Fraud_Detection")

    # check dataset source
    if real_data_path.exists():
        dataset_type = "real_ibm_aml"
        dataset_source_str = str(real_data_path)
        print(f"[DATASET SOURCE] Using real IBM AML dataset: {real_data_path}")
        full_df = pd.read_csv(real_data_path)
        metrics_output_file = models_dir / "evaluation_results_real.json"
    else:
        dataset_type = "synthetic"
        dataset_source_str = str(sample_data_path)
        print(f"[DATASET SOURCE] Using processed Parquet dataset: {sample_data_path}")
        full_df = pd.read_parquet(sample_data_path)
        metrics_output_file = models_dir / "evaluation_results_synthetic.json"

    print(f"loaded {len(full_df)} records into pandas dataframe.")

    # define feature set and target label
    all_features = [
        "amount_paid",
        "sender_tx_count_1h",
        "sender_tx_count_24h",
        "sender_amount_sum_24h",
        "receiver_amount_sum_24h",
        "in_out_ratio_24h",
    ]
    target_col = "is_laundering"

    # step 1: temporal split (80% train, 20% test)
    print("\n--- step 1: temporal train/test split ---")
    train_df, test_df = temporal_train_test_split(full_df, time_col="timestamp", train_ratio=0.8)

    X_train, y_train = train_df[all_features], train_df[target_col]
    X_test, y_test = test_df[all_features], test_df[target_col]

    print(f"train set: {len(X_train)} rows | laundering txs: {y_train.sum()} ({y_train.mean()*100:.2f}%)")
    print(f"test set:  {len(X_test)} rows | laundering txs: {y_test.sum()} ({y_test.mean()*100:.2f}%)")

    # step 2: baseline models comparison & MLflow logging
    print("\n--- step 2: baseline models (dummy & logistic regression) ---")
    with mlflow.start_run(run_name="Baselines"):
        mlflow.log_param("model_type", "Baselines")
        baselines = train_baselines(X_train, y_train, X_test, y_test)
        for model_name, metrics in baselines.items():
            print(f"[{model_name.upper()}] PR-AUC: {metrics['pr_auc']:.4f} | ROC-AUC: {metrics['roc_auc']:.4f}")
            mlflow.log_metric(f"{model_name}_pr_auc", metrics["pr_auc"])
            mlflow.log_metric(f"{model_name}_roc_auc", metrics["roc_auc"])

    # step 3: imbalance handling comparison & MLflow logging
    print("\n--- step 3: imbalance handling comparison ---")
    with mlflow.start_run(run_name="Imbalance_Comparison"):
        imbalance_results = compare_imbalance_handling(X_train, y_train, X_test, y_test)
        for method, metrics in imbalance_results.items():
            print(f"[{method.upper()}] PR-AUC: {metrics['pr_auc']:.4f} | ROC-AUC: {metrics['roc_auc']:.4f}")
            mlflow.log_metric(f"{method}_pr_auc", metrics["pr_auc"])
            mlflow.log_metric(f"{method}_roc_auc", metrics["roc_auc"])

    # step 4: rolling window time-series cross-validation
    print("\n--- step 4: time-series rolling window cross-validation ---")
    cv_metrics = run_time_series_cv(full_df, all_features, target_col=target_col, time_col="timestamp", n_splits=5)
    print(f"rolling window CV PR-AUC: {cv_metrics['mean_pr_auc']:.4f} (+/- {cv_metrics['std_pr_auc']:.4f})")

    # step 5: leakage & feature proxy sanity check (training WITHOUT amount_paid)
    print("\n--- step 5: sanity check (training WITHOUT amount_paid) ---")
    no_amount_features = [f for f in all_features if f != "amount_paid"]
    model_no_amount = lgb.LGBMClassifier(scale_pos_weight=5.0, verbosity=-1, random_state=42)
    model_no_amount.fit(train_df[no_amount_features], y_train)
    probs_no_amount = model_no_amount.predict_proba(test_df[no_amount_features])[:, 1]
    metrics_no_amount = evaluate_model_performance(y_test, probs_no_amount)
    print(f"[WITHOUT amount_paid] PR-AUC: {metrics_no_amount['pr_auc']:.4f} | ROC-AUC: {metrics_no_amount['roc_auc']:.4f}")

    # step 6: concept drift check (Kolmogorov-Smirnov test)
    print("\n--- step 6: concept drift check (kolmogorov-smirnov test) ---")
    drift_report = check_concept_drift(train_df, test_df, all_features)
    for feature, info in drift_report.items():
        status = "DRIFT DETECTED" if info["is_drift_detected"] else "STABLE"
        print(f"  - {feature:<25}: KS = {info['ks_statistic']:.4f}, p-val = {info['p_value']:.4f} [{status}]")

    # step 7: optuna tuning & final model evaluation with MLflow tracking
    print("\n--- step 7: hyperparameter tuning with optuna & lightgbm ---")
    best_params = optimize_lightgbm(X_train, y_train, n_trials=10)
    print(f"optuna best hyper-parameters found:\n{best_params}")

    final_model = lgb.LGBMClassifier(**best_params, verbosity=-1, random_state=42)
    final_model.fit(X_train, y_train)

    test_probs = final_model.predict_proba(X_test)[:, 1]
    lgb_metrics = evaluate_model_performance(y_test, test_probs)

    print(f"\n[LIGHTGBM FINAL TUNED] PR-AUC: {lgb_metrics['pr_auc']:.4f} | ROC-AUC: {lgb_metrics['roc_auc']:.4f}")

    # step 8: business cost threshold optimization
    print("\n--- step 8: business cost threshold optimization ---")
    optimal_thresh, min_cost = find_optimal_business_threshold(
        y_test.values, test_probs, cost_false_positive=50.0, cost_false_negative=500.0
    )
    print(f"optimal decision threshold: {optimal_thresh:.2f} (estimated min business loss: ${min_cost:,.2f})")

    # MLflow logging for final tuned model
    with mlflow.start_run(run_name="Optuna_Tuned_LightGBM_Final"):
        mlflow.log_params(best_params)
        mlflow.log_metric("pr_auc", lgb_metrics["pr_auc"])
        mlflow.log_metric("roc_auc", lgb_metrics["roc_auc"])
        mlflow.log_metric("cv_mean_pr_auc", cv_metrics["mean_pr_auc"])
        mlflow.log_metric("optimal_threshold", optimal_thresh)
        mlflow.log_metric("min_business_loss", min_cost)
        mlflow.lightgbm.log_model(final_model, "model")

    # step 9: SHAP feature importance
    print("\n--- step 9: computing SHAP feature importance ---")
    explainer = shap.TreeExplainer(final_model)
    shap_values = explainer.shap_values(X_test)

    if isinstance(shap_values, list):
        shap_vals = shap_values[1]
    else:
        shap_vals = shap_values

    mean_abs_shap = np.abs(shap_vals).mean(axis=0)
    shap_importance = pd.DataFrame({
        "feature": all_features,
        "mean_abs_shap": mean_abs_shap
    }).sort_values(by="mean_abs_shap", ascending=False)

    print("top features by mean |shap| value:")
    shap_list = []
    for _, row in shap_importance.iterrows():
        print(f"  - {row['feature']:<25}: {row['mean_abs_shap']:.4f}")
        shap_list.append({
            "feature": str(row["feature"]),
            "mean_abs_shap": round(float(row["mean_abs_shap"]), 6)
        })

    # save trained model artifact
    with open(model_output_file, "wb") as f:
        pickle.dump(final_model, f)

    print(f"\nsaved trained lightgbm model to: {model_output_file}")

    # export complete factual evaluation results JSON
    git_commit_hash = get_git_commit_hash()
    evaluation_payload = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit_hash,
        "dataset_type": dataset_type,
        "dataset_source": dataset_source_str,
        "total_records": int(len(full_df)),
        "train_records": int(len(train_df)),
        "test_records": int(len(test_df)),
        "train_laundering_count": int(y_train.sum()),
        "test_laundering_count": int(y_test.sum()),
        "baselines": baselines,
        "imbalance_comparison": imbalance_results,
        "time_series_cv": cv_metrics,
        "sanity_check_no_amount": metrics_no_amount,
        "concept_drift": drift_report,
        "optuna_best_params": best_params,
        "final_model": {
            "pr_auc": float(lgb_metrics["pr_auc"]),
            "roc_auc": float(lgb_metrics["roc_auc"]),
            "optimal_threshold": float(optimal_thresh),
            "min_business_loss": float(min_cost),
        },
        "shap_importance": shap_list,
    }

    with open(metrics_output_file, "w", encoding="utf-8") as f:
        json.dump(evaluation_payload, f, indent=2)

    print(f"saved complete evaluation metrics to: {metrics_output_file}")


if __name__ == "__main__":
    main()

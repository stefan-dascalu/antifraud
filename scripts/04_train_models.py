import sys
import json
import pickle
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Any, List
import pandas as pd
import numpy as np
import shap
import lightgbm as lgb
import mlflow
import mlflow.lightgbm
from sklearn.metrics import confusion_matrix, precision_recall_curve

# add project root to python path
sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.models import (
    temporal_train_test_split,
    temporal_train_calib_test_split,
    train_baselines,
    train_baselines_with_cv,
    compare_imbalance_handling,
    run_time_series_cv,
    check_concept_drift,
    optimize_lightgbm,
    evaluate_model_performance,
    find_optimal_business_threshold,
    compute_bootstrap_ci,
    compute_calibration_curve,
    fit_isotonic_calibration,
    compute_conformal_quantile,
    get_conformal_prediction_interval,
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
    calibrator_output_file = models_dir / "isotonic_calibrator.pkl"

    # initialize mlflow experiment tracking
    mlflow.set_experiment("AML_Fraud_Detection")

    # check dataset source
    if real_data_path.exists():
        dataset_type = "real_ibm_aml"
        dataset_source_str = str(real_data_path)
        print(f"[DATASET SOURCE] Using IBM AMLworld benchmark dataset: {real_data_path}")
        full_df = pd.read_csv(real_data_path)
        metrics_output_file = models_dir / "evaluation_results_real.json"
    else:
        dataset_type = "synthetic"
        dataset_source_str = str(sample_data_path)
        print(f"[DATASET SOURCE] Using processed Parquet feature store: {sample_data_path}")
        full_df = pd.read_parquet(sample_data_path)
        metrics_output_file = models_dir / "evaluation_results_synthetic.json"

    print(f"Loaded {len(full_df)} records into pandas dataframe.")

    # determine amount column
    amount_col = "amount_paid_usd" if "amount_paid_usd" in full_df.columns else "amount_paid"
    
    # 11-feature engineered space (6 tabular + 5 graph/ego-network features)
    tabular_6_cols = [
        amount_col,
        "sender_tx_count_1h",
        "sender_tx_count_24h",
        "sender_amount_sum_24h",
        "receiver_amount_sum_24h",
        "in_out_ratio_24h",
    ]
    
    graph_cols = [
        col for col in ["is_in_cycle", "fan_in_count", "fan_out_count", "degree_in", "degree_out", "scatter_gather_flag"]
        if col in full_df.columns
    ]

    all_features = tabular_6_cols + graph_cols
    target_col = "is_laundering"

    print(f"Engineered feature set ({len(all_features)} features): {all_features}")

    # STEP 1: Temporal 3-Way Chronological Split (70% train, 10% calibration, 20% holdout test)
    print("\n--- STEP 1: CHRONOLOGICAL 3-WAY SPLIT (70% TRAIN / 10% CALIBRATION / 20% TEST) ---")
    train_df, calib_df, test_df = temporal_train_calib_test_split(full_df, time_col="timestamp", train_ratio=0.7, calib_ratio=0.1)

    X_train, y_train = train_df[all_features], train_df[target_col]
    X_calib, y_calib = calib_df[all_features], calib_df[target_col]
    X_test, y_test = test_df[all_features], test_df[target_col]

    print(f"Train set:       {len(X_train)} rows | Laundering: {y_train.sum()} ({y_train.mean()*100:.2f}%)")
    print(f"Calibration set: {len(X_calib)} rows | Laundering: {y_calib.sum()} ({y_calib.mean()*100:.2f}%)")
    print(f"Test set:        {len(X_test)} rows | Laundering: {y_test.sum()} ({y_test.mean()*100:.2f}%)")

    # Combined train+calib for CV
    train_calib_df = pd.concat([train_df, calib_df], axis=0).reset_index(drop=True)

    # STEP 2: Baseline Models with expanding-window Time-Series CV
    print("\n--- STEP 2: BASELINE MODELS & CROSS-VALIDATION ERROR BARS ---")
    baselines_test = train_baselines(X_train, y_train, X_test, y_test)
    baselines_cv = train_baselines_with_cv(train_calib_df, all_features, target_col=target_col, time_col="timestamp", n_splits=5)

    for m_name, m_res in baselines_test.items():
        cv_res = baselines_cv.get(m_name, {"mean_pr_auc": 0.0, "std_pr_auc": 0.0})
        print(f"[{m_name.upper()}] Test PR-AUC: {m_res['pr_auc']:.4f} | 5-Fold CV PR-AUC: {cv_res['mean_pr_auc']:.4f} (+/- {cv_res['std_pr_auc']:.4f})")

    # STEP 3: Systematic 6-Point Feature Ablation Study
    print("\n--- STEP 3: SYSTEMATIC 6-POINT FEATURE ABLATION STUDY ---")
    ablation_definitions = {
        "1_amount_only": [amount_col],
        "2_tabular_6_features": tabular_6_cols,
        "3_plus_is_in_cycle": tabular_6_cols + [c for c in ["is_in_cycle"] if c in all_features],
        "4_plus_fan_in_out": tabular_6_cols + [c for c in ["is_in_cycle", "fan_in_count", "fan_out_count"] if c in all_features],
        "5_plus_degrees": tabular_6_cols + [c for c in ["is_in_cycle", "fan_in_count", "fan_out_count", "degree_in", "degree_out"] if c in all_features],
        "6_full_11_features_with_scatter_gather": all_features,
        "sanity_check_without_amount": [f for f in all_features if f != amount_col],
    }

    ablation_results = {}
    for ab_name, ab_cols in ablation_definitions.items():
        m_ab = lgb.LGBMClassifier(verbosity=-1, random_state=42)
        m_ab.fit(train_df[ab_cols], y_train)
        p_ab = m_ab.predict_proba(test_df[ab_cols])[:, 1]
        eval_ab = evaluate_model_performance(y_test.values, p_ab)
        ablation_results[ab_name] = {
            "pr_auc": eval_ab["pr_auc"],
            "roc_auc": eval_ab["roc_auc"],
            "num_features": len(ab_cols),
            "features": ab_cols,
        }
        print(f"  - {ab_name:<40}: PR-AUC = {eval_ab['pr_auc']:.4f} | ROC-AUC = {eval_ab['roc_auc']:.4f} ({len(ab_cols)} feats)")

    # STEP 4: Imbalance Handling Comparison
    print("\n--- STEP 4: IMBALANCE HANDLING COMPARISON ---")
    imbalance_results = compare_imbalance_handling(X_train, y_train, X_test, y_test)
    for method, metrics in imbalance_results.items():
        print(f"[{method.upper()}] PR-AUC: {metrics['pr_auc']:.4f} | ROC-AUC: {metrics['roc_auc']:.4f}")

    # STEP 5: Multiple-Testing Corrected Concept Drift Test (KS Test with Bonferroni & FDR)
    print("\n--- STEP 5: CONCEPT DRIFT ANALYSIS (BONFERRONI & BENJAMINI-HOCHBERG FDR) ---")
    drift_report = check_concept_drift(train_df, test_df, all_features, alpha=0.05)
    for feature, info in drift_report.items():
        status = "DRIFT DETECTED" if info["is_drift_detected"] else "STABLE"
        print(f"  - {feature:<25}: KS = {info['ks_statistic']:.4f}, p = {info['p_value']:.6f} [Bonferroni: {info['is_drift_bonferroni']}, FDR: {info['is_drift_fdr']} -> {status}]")

    # STEP 6: Optuna Bayesian Hyperparameter Optimization
    print("\n--- STEP 6: BAYESIAN HYPERPARAMETER OPTIMIZATION (OPTUNA - 25 TRIALS) ---")
    best_params = optimize_lightgbm(X_train, y_train, n_trials=25)
    print(f"Optuna Best Hyperparameters:\n{json.dumps(best_params, indent=2)}")

    # Fit final tuned LightGBM model on train set
    final_model = lgb.LGBMClassifier(**best_params)
    final_model.fit(X_train, y_train)

    raw_calib_probs = final_model.predict_proba(X_calib)[:, 1]
    raw_test_probs = final_model.predict_proba(X_test)[:, 1]

    # STEP 7: Isotonic Probability Calibration & Reliability Diagram
    print("\n--- STEP 7: ISOTONIC PROBABILITY CALIBRATION & RELIABILITY CURVES ---")
    isotonic_calibrator = fit_isotonic_calibration(raw_calib_probs, y_calib.values)
    calibrated_test_probs = isotonic_calibrator.transform(raw_test_probs)

    uncalib_curve = compute_calibration_curve(y_test.values, raw_test_probs, n_bins=10)
    calibrated_curve = compute_calibration_curve(y_test.values, calibrated_test_probs, n_bins=10)

    print(f"Raw Model:        Brier Score = {uncalib_curve['brier_score']:.4f}, ECE = {uncalib_curve['expected_calibration_error_ece']:.4f}")
    print(f"Calibrated Model: Brier Score = {calibrated_curve['brier_score']:.4f}, ECE = {calibrated_curve['expected_calibration_error_ece']:.4f}")

    # STEP 8: Bootstrapped 95% Confidence Intervals (1,000 resamples)
    print("\n--- STEP 8: NON-PARAMETRIC BOOTSTRAP CONFIDENCE INTERVALS (1,000 RESAMPLES) ---")
    bootstrap_ci = compute_bootstrap_ci(y_test.values, raw_test_probs, n_iterations=1000, ci_level=0.95, random_state=42)
    print(f"Test PR-AUC 95% CI:  {bootstrap_ci['pr_auc']['ci_lower_2_5']:.4f} - {bootstrap_ci['pr_auc']['ci_upper_97_5']:.4f} (Mean: {bootstrap_ci['pr_auc']['mean']:.4f} +/- {bootstrap_ci['pr_auc']['std']:.4f})")
    print(f"Test ROC-AUC 95% CI: {bootstrap_ci['roc_auc']['ci_lower_2_5']:.4f} - {bootstrap_ci['roc_auc']['ci_upper_97_5']:.4f} (Mean: {bootstrap_ci['roc_auc']['mean']:.4f} +/- {bootstrap_ci['roc_auc']['std']:.4f})")

    # STEP 9: Split Conformal Prediction Quantile (90% Coverage Guarantee)
    print("\n--- STEP 9: SPLIT CONFORMAL PREDICTION (90% COVERAGE GUARANTEE) ---")
    calibrated_calib_probs = isotonic_calibrator.transform(raw_calib_probs)
    conformal_q = compute_conformal_quantile(calibrated_calib_probs, y_calib.values, coverage=0.90)
    print(f"Conformal nonconformity quantile (90% coverage): q = {conformal_q:.4f}")

    # Final evaluation & 5-fold CV
    final_eval = evaluate_model_performance(y_test.values, raw_test_probs)
    cv_metrics = run_time_series_cv(full_df, all_features, target_col=target_col, time_col="timestamp", n_splits=5, lgbm_params=best_params)
    print(f"\n[LIGHTGBM FINAL TUNED] Test PR-AUC: {final_eval['pr_auc']:.4f} | 5-Fold CV PR-AUC: {cv_metrics['mean_pr_auc']:.4f} (+/- {cv_metrics['std_pr_auc']:.4f})")

    # STEP 10: Financial Cost Threshold Optimization (Raw vs Calibrated)
    print("\n--- STEP 10: FINANCIAL COST THRESHOLD OPTIMIZATION & WORKLOAD CAPACITY ---")
    operational_stats_raw = find_optimal_business_threshold(
        y_test.values, raw_test_probs, cost_false_positive=50.0, cost_false_negative=500.0, daily_tx_volume_estimate=100_000
    )
    operational_stats_calib = find_optimal_business_threshold(
        y_test.values, calibrated_test_probs, cost_false_positive=50.0, cost_false_negative=500.0, daily_tx_volume_estimate=100_000
    )

    opt_t = float(operational_stats_raw["optimal_threshold"])
    print(f"Raw Optimal Threshold:        {opt_t:.2f} (Loss: ${operational_stats_raw['min_business_loss']:,.2f}, Alert Rate: {operational_stats_raw['alert_rate_pct']:.2f}%)")
    print(f"Calibrated Optimal Threshold: {operational_stats_calib['optimal_threshold']:.2f} (Loss: ${operational_stats_calib['min_business_loss']:,.2f}, Alert Rate: {operational_stats_calib['alert_rate_pct']:.2f}%)")

    # Confusion matrix at optimal threshold
    preds_opt = (raw_test_probs >= opt_t).astype(int)
    cm = confusion_matrix(y_test.values, preds_opt)
    tn, fp, fn, tp = [int(v) for v in cm.ravel()]
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1_val = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0

    confusion_matrix_summary = {
        "threshold": opt_t,
        "true_positives": tp,
        "false_positives": fp,
        "true_negatives": tn,
        "false_negatives": fn,
        "precision": round(float(prec), 4),
        "recall": round(float(rec), 4),
        "f1_score": round(float(f1_val), 4),
        "total_test_samples": int(len(y_test)),
    }

    # Generate Precision-Recall Curve samples (30 points)
    prec_arr, rec_arr, thresh_arr = precision_recall_curve(y_test.values, raw_test_probs)
    step = max(1, len(thresh_arr) // 30)
    pr_curve_samples = []
    for i in range(0, len(thresh_arr), step):
        pr_curve_samples.append({
            "threshold": round(float(thresh_arr[i]), 4),
            "precision": round(float(prec_arr[i]), 4),
            "recall": round(float(rec_arr[i]), 4)
        })
    pr_curve_samples.append({
        "threshold": 1.0,
        "precision": round(float(prec_arr[-1]), 4),
        "recall": round(float(rec_arr[-1]), 4)
    })

    # STEP 11: TreeExplainer SHAP Local Attribution for all 11 features
    print("\n--- STEP 11: TREEEXPLAINER SHAP LOCAL FEATURE IMPORTANCES ---")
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

    shap_list = []
    for _, row in shap_importance.iterrows():
        print(f"  - {row['feature']:<25}: {row['mean_abs_shap']:.4f}")
        shap_list.append({
            "feature": str(row["feature"]),
            "mean_abs_shap": round(float(row["mean_abs_shap"]), 6)
        })

    # Sample concrete case with conformal interval
    flagged_pos_indices = np.where((raw_test_probs >= opt_t) & (y_test.values == 1))[0]
    sample_idx = int(flagged_pos_indices[0]) if len(flagged_pos_indices) > 0 else 0
    sample_row = X_test.iloc[sample_idx].to_dict()
    sample_shap = {col: round(float(val), 4) for col, val in zip(all_features, shap_vals[sample_idx])}
    sample_conformal = get_conformal_prediction_interval(calibrated_test_probs[sample_idx], conformal_q, threshold=opt_t)

    # Save Serialized Model Binary & Calibrator
    with open(model_output_file, "wb") as f:
        pickle.dump(final_model, f)
    with open(calibrator_output_file, "wb") as f:
        pickle.dump({
            "calibrator": isotonic_calibrator,
            "conformal_q": conformal_q,
            "optimal_threshold": opt_t,
            "feature_names": all_features,
        }, f)
    print(f"\nSaved trained model binary to: {model_output_file}")
    print(f"Saved calibrator & conformal artifact to: {calibrator_output_file}")

    with mlflow.start_run(run_name="Tuned_LightGBM_Final"):
        mlflow.log_params(best_params)
        mlflow.log_metric("pr_auc", final_eval["pr_auc"])
        mlflow.log_metric("roc_auc", final_eval["roc_auc"])
        mlflow.log_metric("cv_mean_pr_auc", cv_metrics["mean_pr_auc"])
        mlflow.log_metric("cv_std_pr_auc", cv_metrics["std_pr_auc"])
        mlflow.log_metric("bootstrap_pr_auc_mean", bootstrap_ci["pr_auc"]["mean"])
        mlflow.log_metric("calibrated_brier_score", calibrated_curve["brier_score"])
        mlflow.log_metric("conformal_quantile_90", conformal_q)
        mlflow.lightgbm.log_model(final_model, "model")

    # STEP 12: Export Comprehensive Factual Audit JSON
    git_commit_hash = get_git_commit_hash()
    evaluation_payload = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit_hash,
        "dataset_type": dataset_type,
        "dataset_source": dataset_source_str,
        "total_records": int(len(full_df)),
        "train_records": int(len(train_df)),
        "calib_records": int(len(calib_df)),
        "test_records": int(len(test_df)),
        "train_laundering_count": int(y_train.sum()),
        "calib_laundering_count": int(y_calib.sum()),
        "test_laundering_count": int(y_test.sum()),
        "baselines": {
            "test_set": baselines_test,
            "cv_expanding_window": baselines_cv,
        },
        "ablation_study": ablation_results,
        "imbalance_comparison": imbalance_results,
        "time_series_cv": cv_metrics,
        "bootstrap_confidence_intervals": bootstrap_ci,
        "calibration_analysis": {
            "uncalibrated": uncalib_curve,
            "calibrated_isotonic": calibrated_curve,
        },
        "conformal_prediction": {
            "coverage_guarantee": 0.90,
            "nonconformity_quantile_q": round(float(conformal_q), 4),
            "sample_interval": sample_conformal,
        },
        "concept_drift_corrected": drift_report,
        "optuna_best_params": best_params,
        "final_model": {
            "pr_auc": float(final_eval["pr_auc"]),
            "roc_auc": float(final_eval["roc_auc"]),
            "cv_mean_pr_auc": float(cv_metrics["mean_pr_auc"]),
            "cv_std_pr_auc": float(cv_metrics["std_pr_auc"]),
            "optimal_threshold": float(operational_stats_raw["optimal_threshold"]),
            "min_business_loss": float(operational_stats_raw["min_business_loss"]),
            "alert_rate_pct": float(operational_stats_raw["alert_rate_pct"]),
            "estimated_daily_alerts_per_100k": int(operational_stats_raw["estimated_daily_alerts_per_100k"]),
            "estimated_analysts_fte": float(operational_stats_raw["estimated_analysts_fte"]),
            "cost_sensitivity_sweep": operational_stats_raw["cost_sensitivity_sweep"],
            "calibrated_optimal_threshold": float(operational_stats_calib["optimal_threshold"]),
            "calibrated_min_business_loss": float(operational_stats_calib["min_business_loss"]),
        },
        "confusion_matrix": confusion_matrix_summary,
        "precision_recall_curve": pr_curve_samples,
        "shap_importance": shap_list,
    }

    with open(metrics_output_file, "w", encoding="utf-8") as f:
        json.dump(evaluation_payload, f, indent=2)

    print(f"[AUDIT EXPORT] Saved complete evaluation results artifact to: {metrics_output_file}")


if __name__ == "__main__":
    main()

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
    train_baselines,
    train_baselines_with_cv,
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

    # determine amount column (amount_paid_usd if present, else amount_paid)
    amount_col = "amount_paid_usd" if "amount_paid_usd" in full_df.columns else "amount_paid"
    
    # 7-feature engineered set
    all_features = [
        amount_col,
        "sender_tx_count_1h",
        "sender_tx_count_24h",
        "sender_amount_sum_24h",
        "receiver_amount_sum_24h",
        "in_out_ratio_24h",
    ]
    if "is_in_cycle" in full_df.columns:
        all_features.append("is_in_cycle")

    target_col = "is_laundering"

    # STEP 1: Temporal Split (80% train, 20% test)
    print("\n--- STEP 1: TEMPORAL TRAIN/TEST SPLIT (80/20 CHRONOLOGICAL) ---")
    train_df, test_df = temporal_train_test_split(full_df, time_col="timestamp", train_ratio=0.8)

    X_train, y_train = train_df[all_features], train_df[target_col]
    X_test, y_test = test_df[all_features], test_df[target_col]

    print(f"Train set: {len(X_train)} rows | Laundering txs: {y_train.sum()} ({y_train.mean()*100:.2f}%)")
    print(f"Test set:  {len(X_test)} rows | Laundering txs: {y_test.sum()} ({y_test.mean()*100:.2f}%)")

    # STEP 2: Baseline Models with expanding-window Time-Series CV
    print("\n--- STEP 2: BASELINE MODELS & CROSS-VALIDATION ERROR BARS ---")
    baselines_test = train_baselines(X_train, y_train, X_test, y_test)
    baselines_cv = train_baselines_with_cv(full_df, all_features, target_col=target_col, time_col="timestamp", n_splits=5)

    for m_name, m_res in baselines_test.items():
        cv_res = baselines_cv.get(m_name, {"mean_pr_auc": 0.0, "std_pr_auc": 0.0})
        print(f"[{m_name.upper()}] Test PR-AUC: {m_res['pr_auc']:.4f} | 5-Fold CV PR-AUC: {cv_res['mean_pr_auc']:.4f} (+/- {cv_res['std_pr_auc']:.4f})")

    # STEP 3: Systematic Feature Ablation Study
    print("\n--- STEP 3: SYSTEMATIC FEATURE ABLATION STUDY ---")
    tabular_features = [f for f in all_features if f != "is_in_cycle"]
    no_amount_features = [f for f in all_features if f != amount_col]

    ablation_results = {}

    # Ablation 1: Single-Feature Baseline (amount only)
    m_amount = lgb.LGBMClassifier(verbosity=-1, random_state=42)
    m_amount.fit(train_df[[amount_col]], y_train)
    p_amount = m_amount.predict_proba(test_df[[amount_col]])[:, 1]
    ablation_results["single_feature_amount_only"] = evaluate_model_performance(y_test, p_amount)

    # Ablation 2: 6 Tabular Features Only (without graph cycle)
    m_tabular = lgb.LGBMClassifier(verbosity=-1, random_state=42)
    m_tabular.fit(train_df[tabular_features], y_train)
    p_tabular = m_tabular.predict_proba(test_df[tabular_features])[:, 1]
    ablation_results["tabular_only_6_features"] = evaluate_model_performance(y_test, p_tabular)

    # Ablation 3: 7 Full Features (6 Tabular + Graph Cycle)
    m_full = lgb.LGBMClassifier(verbosity=-1, random_state=42)
    m_full.fit(X_train, y_train)
    p_full = m_full.predict_proba(X_test)[:, 1]
    ablation_results["full_7_features_with_graph_cycle"] = evaluate_model_performance(y_test, p_full)

    # Ablation 4: Velocity & Graph Proxy Check (WITHOUT amount)
    m_no_amount = lgb.LGBMClassifier(verbosity=-1, random_state=42)
    m_no_amount.fit(train_df[no_amount_features], y_train)
    p_no_amount = m_no_amount.predict_proba(test_df[no_amount_features])[:, 1]
    ablation_results["without_amount_paid"] = evaluate_model_performance(y_test, p_no_amount)

    for ab_name, ab_eval in ablation_results.items():
        print(f"  - {ab_name:<35}: PR-AUC = {ab_eval['pr_auc']:.4f} | ROC-AUC = {ab_eval['roc_auc']:.4f}")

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

    # Fit final tuned LightGBM model
    final_model = lgb.LGBMClassifier(**best_params, verbosity=-1, random_state=42)
    final_model.fit(X_train, y_train)

    test_probs = final_model.predict_proba(X_test)[:, 1]
    final_eval = evaluate_model_performance(y_test, test_probs)

    # 5-fold expanding-window cross-validation for final tuned model
    cv_metrics = run_time_series_cv(full_df, all_features, target_col=target_col, time_col="timestamp", n_splits=5, lgbm_params=best_params)
    print(f"\n[LIGHTGBM FINAL TUNED] Test PR-AUC: {final_eval['pr_auc']:.4f} | 5-Fold CV PR-AUC: {cv_metrics['mean_pr_auc']:.4f} (+/- {cv_metrics['std_pr_auc']:.4f})")

    # STEP 7: Business Cost Threshold Optimization & Operational Capacity Analysis
    print("\n--- STEP 7: FINANCIAL COST THRESHOLD OPTIMIZATION & WORKLOAD CAPACITY ---")
    operational_stats = find_optimal_business_threshold(
        y_test.values, test_probs, cost_false_positive=50.0, cost_false_negative=500.0, daily_tx_volume_estimate=100_000
    )
    opt_t = float(operational_stats["optimal_threshold"])
    print(f"Optimal Threshold: {opt_t:.2f}")
    print(f"Min Business Loss on Test Set: ${operational_stats['min_business_loss']:,.2f}")
    print(f"Alert Rate: {operational_stats['alert_rate_pct']:.3f}% (Est. {operational_stats['estimated_daily_alerts_per_100k']} daily alerts per 100k txs)")
    print(f"Compliance Analysts Needed (FTE): {operational_stats['estimated_analysts_fte']} analysts (assuming 15 min/case)")

    # Compute exact Confusion Matrix at optimal threshold
    preds_opt = (test_probs >= opt_t).astype(int)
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
    prec_arr, rec_arr, thresh_arr = precision_recall_curve(y_test.values, test_probs)
    step = max(1, len(thresh_arr) // 30)
    pr_curve_samples = []
    for i in range(0, len(thresh_arr), step):
        pr_curve_samples.append({
            "threshold": round(float(thresh_arr[i]), 4),
            "precision": round(float(prec_arr[i]), 4),
            "recall": round(float(rec_arr[i]), 4)
        })
    # Add final endpoint
    pr_curve_samples.append({
        "threshold": 1.0,
        "precision": round(float(prec_arr[-1]), 4),
        "recall": round(float(rec_arr[-1]), 4)
    })

    # Generate Threshold vs Business Loss & Capacity curve points
    threshold_curve_points = []
    for t_val in np.linspace(0.02, 0.98, 49):
        p_bin = (test_probs >= t_val).astype(int)
        c_fp = np.sum((y_test.values == 0) & (p_bin == 1))
        c_fn = np.sum((y_test.values == 1) & (p_bin == 0))
        t_loss = float(c_fp * 50.0 + c_fn * 500.0)
        t_alert_pct = float(np.mean(p_bin) * 100.0)
        t_daily_alerts = int(round((t_alert_pct / 100.0) * 100_000))
        t_fte = round((t_daily_alerts * 15.0) / (60.0 * 8.0), 1)
        threshold_curve_points.append({
            "threshold": round(float(t_val), 2),
            "business_loss": round(t_loss, 2),
            "alert_rate_pct": round(t_alert_pct, 2),
            "daily_alerts_per_100k": t_daily_alerts,
            "analysts_fte": t_fte
        })

    # STEP 8: TreeExplainer SHAP Local Attribution
    print("\n--- STEP 8: TREEEXPLAINER SHAP LOCAL FEATURE IMPORTANCES ---")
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

    # Extract concrete test set sample for individual waterfall demonstration
    flagged_pos_indices = np.where((test_probs >= opt_t) & (y_test.values == 1))[0]
    sample_idx = int(flagged_pos_indices[0]) if len(flagged_pos_indices) > 0 else 0
    sample_row = X_test.iloc[sample_idx].to_dict()
    sample_shap = {col: round(float(val), 4) for col, val in zip(all_features, shap_vals[sample_idx])}
    base_val = float(explainer.expected_value[1]) if isinstance(explainer.expected_value, (list, np.ndarray)) else float(explainer.expected_value)

    # Narrative for sample waterfall
    sorted_sample_shap = sorted(sample_shap.items(), key=lambda x: x[1], reverse=True)
    top_driver_name, _ = sorted_sample_shap[0]
    desc_map = {
        "amount_paid_usd": f"a high normalized transfer amount of ${sample_row.get('amount_paid_usd', 0):,.2f}",
        "sender_amount_sum_24h": f"a large cumulative 24h outbound volume of ${sample_row.get('sender_amount_sum_24h', 0):,.2f}",
        "in_out_ratio_24h": f"an abnormal pass-through in/out ratio of {sample_row.get('in_out_ratio_24h', 0):.2f}",
        "receiver_amount_sum_24h": f"a large cumulative 24h inbound volume of ${sample_row.get('receiver_amount_sum_24h', 0):,.2f}",
        "sender_tx_count_24h": f"an intense 24h transfer frequency ({int(sample_row.get('sender_tx_count_24h', 0))} txs)",
        "is_in_cycle": "participation in a 3-hop circular layering cycle (A -> B -> C -> A)",
        "sender_tx_count_1h": f"an elevated 1h transfer velocity ({int(sample_row.get('sender_tx_count_1h', 0))} txs)",
    }
    sample_narrative = (
        f"ALERT: Transaction flagged with fraud risk score of {test_probs[sample_idx]:.2%} "
        f"(Optimal Threshold: {opt_t:.2f}). Primary risk driver is {desc_map.get(top_driver_name, top_driver_name)}, "
        f"indicating potential money laundering or mule account structuring."
    )

    individual_waterfall_case = {
        "test_sample_index": sample_idx,
        "ground_truth_label": int(y_test.values[sample_idx]),
        "predicted_probability": round(float(test_probs[sample_idx]), 4),
        "is_flagged_alert": bool(test_probs[sample_idx] >= opt_t),
        "base_value_log_odds": round(base_val, 4),
        "input_features": {k: float(v) for k, v in sample_row.items()},
        "shap_contributions": sample_shap,
        "narrative_explanation": sample_narrative
    }

    # STEP 9: Save Serialized Model Binary & MLflow Logging
    with open(model_output_file, "wb") as f:
        pickle.dump(final_model, f)
    print(f"\nSaved trained model binary to: {model_output_file}")

    with mlflow.start_run(run_name="Tuned_LightGBM_Final"):
        mlflow.log_params(best_params)
        mlflow.log_metric("pr_auc", final_eval["pr_auc"])
        mlflow.log_metric("roc_auc", final_eval["roc_auc"])
        mlflow.log_metric("cv_mean_pr_auc", cv_metrics["mean_pr_auc"])
        mlflow.log_metric("cv_std_pr_auc", cv_metrics["std_pr_auc"])
        mlflow.log_metric("optimal_threshold", operational_stats["optimal_threshold"])
        mlflow.log_metric("min_business_loss", operational_stats["min_business_loss"])
        mlflow.lightgbm.log_model(final_model, "model")

    # STEP 10: Export Comprehensive Factual Audit JSON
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
        "baselines": {
            "test_set": baselines_test,
            "cv_expanding_window": baselines_cv,
        },
        "ablation_study": ablation_results,
        "imbalance_comparison": imbalance_results,
        "time_series_cv": cv_metrics,
        "concept_drift_corrected": drift_report,
        "optuna_best_params": best_params,
        "final_model": {
            "pr_auc": float(final_eval["pr_auc"]),
            "roc_auc": float(final_eval["roc_auc"]),
            "cv_mean_pr_auc": float(cv_metrics["mean_pr_auc"]),
            "cv_std_pr_auc": float(cv_metrics["std_pr_auc"]),
            "optimal_threshold": float(operational_stats["optimal_threshold"]),
            "min_business_loss": float(operational_stats["min_business_loss"]),
            "alert_rate_pct": float(operational_stats["alert_rate_pct"]),
            "estimated_daily_alerts_per_100k": int(operational_stats["estimated_daily_alerts_per_100k"]),
            "estimated_analysts_fte": float(operational_stats["estimated_analysts_fte"]),
            "cost_sensitivity_sweep": operational_stats["cost_sensitivity_sweep"],
        },
        "confusion_matrix": confusion_matrix_summary,
        "precision_recall_curve": pr_curve_samples,
        "threshold_curve": threshold_curve_points,
        "shap_importance": shap_list,
        "individual_waterfall_case": individual_waterfall_case,
    }

    with open(metrics_output_file, "w", encoding="utf-8") as f:
        json.dump(evaluation_payload, f, indent=2)

    print(f"[AUDIT EXPORT] Saved complete evaluation results artifact to: {metrics_output_file}")


if __name__ == "__main__":
    main()

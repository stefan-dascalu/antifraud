import json
import pickle
import sys
from pathlib import Path
from typing import Dict, Any, List
import numpy as np
import pandas as pd

# add project root to python path
sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.models import temporal_train_calib_test_split


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    features_path = project_root / "data" / "processed" / "features.parquet"
    model_path = project_root / "data" / "models" / "lightgbm_model.pkl"
    calibrator_path = project_root / "data" / "models" / "isotonic_calibrator.pkl"
    eval_json_path = project_root / "data" / "models" / "evaluation_results_synthetic.json"
    output_report_path = project_root / "data" / "processed" / "adversarial_stress_test_results.json"

    print("[ADVERSARIAL STRESS TEST] Loading feature store and trained model...")
    df = pd.read_parquet(features_path)

    with open(model_path, "rb") as f:
        model = pickle.load(f)

    with open(calibrator_path, "rb") as f:
        calib_data = pickle.load(f)
        optimal_threshold = calib_data.get("optimal_threshold", 0.55)
        feature_names = calib_data.get("feature_names", [
            "amount_paid_usd", "sender_tx_count_1h", "sender_tx_count_24h",
            "sender_amount_sum_24h", "receiver_amount_sum_24h", "in_out_ratio_24h",
            "is_in_cycle", "fan_in_count", "fan_out_count", "degree_in", "degree_out", "scatter_gather_flag"
        ])

    # 3-way split to extract exact holdout test set
    _, _, test_df = temporal_train_calib_test_split(df, time_col="timestamp", train_ratio=0.7, calib_ratio=0.1)

    # filter known illicit (laundering) transactions in test set
    illicit_df = test_df[test_df["is_laundering"] == 1].copy().reset_index(drop=True)
    n_illicit = len(illicit_df)
    print(f"Test set total illicit samples: {n_illicit}")

    # Baseline performance on unperturbed illicit transactions
    X_unperturbed = illicit_df[feature_names]
    unperturbed_probs = model.predict_proba(X_unperturbed)[:, 1]
    unperturbed_flagged = (unperturbed_probs >= optimal_threshold).astype(int)
    baseline_detected = int(np.sum(unperturbed_flagged))
    baseline_recall = float(baseline_detected / n_illicit)

    print(f"Unperturbed Illicit Transactions Detected: {baseline_detected}/{n_illicit} (Recall: {baseline_recall*100:.2f}%)")

    # =========================================================================
    # ATTACK 1: Smurfing / Amount Splitting
    # Split single high-value transfer into 4 smaller sub-transfers (amount / 4)
    # to evade transaction size triggers while holding daily total volume constant.
    # =========================================================================
    df_smurfing = X_unperturbed.copy()
    df_smurfing["amount_paid_usd"] = df_smurfing["amount_paid_usd"] / 4.0
    # Sender 1h and 24h transaction counts increase by 3
    df_smurfing["sender_tx_count_1h"] = df_smurfing["sender_tx_count_1h"] + 3
    df_smurfing["sender_tx_count_24h"] = df_smurfing["sender_tx_count_24h"] + 3

    probs_smurfing = model.predict_proba(df_smurfing)[:, 1]
    flagged_smurfing = (probs_smurfing >= optimal_threshold).astype(int)
    detected_smurfing = int(np.sum(flagged_smurfing))
    recall_smurfing = float(detected_smurfing / n_illicit)
    evaded_smurfing = baseline_detected - detected_smurfing

    # =========================================================================
    # ATTACK 2: Temporal Staggering (Window Escape)
    # Stagger transfers to fall just outside the 1-hour micro-window (e.g. 75 min apart)
    # Resetting sender_tx_count_1h to 1 while retaining 24h cumulative volume.
    # =========================================================================
    df_timing = X_unperturbed.copy()
    df_timing["sender_tx_count_1h"] = 1

    probs_timing = model.predict_proba(df_timing)[:, 1]
    flagged_timing = (probs_timing >= optimal_threshold).astype(int)
    detected_timing = int(np.sum(flagged_timing))
    recall_timing = float(detected_timing / n_illicit)
    evaded_timing = baseline_detected - detected_timing

    # =========================================================================
    # ATTACK 3: Graph Topology Obfuscation / Decoy Dispersion
    # Add decoy counterparty hops to break 3-hop cycles (is_in_cycle -> 0)
    # and inflate fan-out count to diffuse single-pair pass-through ratios.
    # =========================================================================
    df_graph_evasion = X_unperturbed.copy()
    df_graph_evasion["is_in_cycle"] = 0
    df_graph_evasion["in_out_ratio_24h"] = 1.0  # balance mule inflow and outflow perfectly
    df_graph_evasion["scatter_gather_flag"] = 0

    probs_graph = model.predict_proba(df_graph_evasion)[:, 1]
    flagged_graph = (probs_graph >= optimal_threshold).astype(int)
    detected_graph = int(np.sum(flagged_graph))
    recall_graph = float(detected_graph / n_illicit)
    evaded_graph = baseline_detected - detected_graph

    # =========================================================================
    # ATTACK 4: Combined Multi-Vector Adaptive Evasion
    # Smurfing + Staggered Timing + Cycle Obfuscation
    # =========================================================================
    df_combined = X_unperturbed.copy()
    df_combined["amount_paid_usd"] = df_combined["amount_paid_usd"] / 4.0
    df_combined["sender_tx_count_1h"] = 1
    df_combined["is_in_cycle"] = 0
    df_combined["in_out_ratio_24h"] = 1.0
    df_combined["scatter_gather_flag"] = 0

    probs_combined = model.predict_proba(df_combined)[:, 1]
    flagged_combined = (probs_combined >= optimal_threshold).astype(int)
    detected_combined = int(np.sum(flagged_combined))
    recall_combined = float(detected_combined / n_illicit)
    evaded_combined = baseline_detected - detected_combined

    results = {
        "timestamp": pd.Timestamp.now().isoformat(),
        "optimal_decision_threshold": optimal_threshold,
        "total_test_illicit_samples": n_illicit,
        "baseline_unperturbed": {
            "detected_count": baseline_detected,
            "recall": round(baseline_recall, 4),
            "mean_risk_score": round(float(np.mean(unperturbed_probs)), 4),
        },
        "stress_test_scenarios": {
            "amount_smurfing_split_4x": {
                "description": "Splits transfer into 4 smaller sub-amounts to bypass transaction volume thresholds",
                "detected_count": detected_smurfing,
                "recall": round(recall_smurfing, 4),
                "evaded_count": evaded_smurfing,
                "evasion_rate_pct": round((evaded_smurfing / max(baseline_detected, 1)) * 100, 2),
                "mean_risk_score": round(float(np.mean(probs_smurfing)), 4),
            },
            "temporal_staggering_1h_escape": {
                "description": "Staggers transaction timing to fall outside 1-hour rolling window (sender_tx_count_1h=1)",
                "detected_count": detected_timing,
                "recall": round(recall_timing, 4),
                "evaded_count": evaded_timing,
                "evasion_rate_pct": round((evaded_timing / max(baseline_detected, 1)) * 100, 2),
                "mean_risk_score": round(float(np.mean(probs_timing)), 4),
            },
            "graph_topology_obfuscation": {
                "description": "Injects decoy intermediaries to break 3-hop cycles and normalizes pass-through ratio to 1.0",
                "detected_count": detected_graph,
                "recall": round(recall_graph, 4),
                "evaded_count": evaded_graph,
                "evasion_rate_pct": round((evaded_graph / max(baseline_detected, 1)) * 100, 2),
                "mean_risk_score": round(float(np.mean(probs_graph)), 4),
            },
            "combined_adaptive_attack": {
                "description": "Simultaneous smurfing, 1h window escape, and cycle obfuscation",
                "detected_count": detected_combined,
                "recall": round(recall_combined, 4),
                "evaded_count": evaded_combined,
                "evasion_rate_pct": round((evaded_combined / max(baseline_detected, 1)) * 100, 2),
                "mean_risk_score": round(float(np.mean(probs_combined)), 4),
            },
        },
    }

    print("\n--- ADVERSARIAL STRESS TEST SUMMARY ---")
    print(f"1. Baseline Unperturbed Recall:               {baseline_recall*100:.2f}% ({baseline_detected}/{n_illicit})")
    print(f"2. Smurfing Attack (4x Split) Recall:         {recall_smurfing*100:.2f}% (Evasion: {results['stress_test_scenarios']['amount_smurfing_split_4x']['evasion_rate_pct']}%)")
    print(f"3. Timing Staggering (1h Escape) Recall:      {recall_timing*100:.2f}% (Evasion: {results['stress_test_scenarios']['temporal_staggering_1h_escape']['evasion_rate_pct']}%)")
    print(f"4. Graph Topology Obfuscation Recall:         {recall_graph*100:.2f}% (Evasion: {results['stress_test_scenarios']['graph_topology_obfuscation']['evasion_rate_pct']}%)")
    print(f"5. Combined Adaptive Multi-Vector Recall:     {recall_combined*100:.2f}% (Evasion: {results['stress_test_scenarios']['combined_adaptive_attack']['evasion_rate_pct']}%)")

    with open(output_report_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"\n[STRESS TEST EXPORT] Saved adversarial results to: {output_report_path}")


if __name__ == "__main__":
    main()

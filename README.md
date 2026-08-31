# AML Anti-Money Laundering Detection Pipeline

## 1. Problem Statement
Money laundering and financial crime surveillance require capturing temporal entity-level behavioral patterns, currency-normalized volume shifts, and cyclic network layering typologies across high-volume payment streams. Standard isolated transaction classification fails to identify mule structuring, pass-through velocity bursts, and circular funds flow. 

This project implements an end-to-end production-grade machine learning and data engineering system that:
1. Ingests raw financial transaction logs and applies schema validation with **Foreign Exchange (FX) currency normalization**.
2. Computes backward-looking rolling behavioral aggregations and extracts **structural graph and ego-network features (`fan_in_count`, `fan_out_count`, `degree_in`, `degree_out`, `scatter_gather_flag`, `is_in_cycle`)** using PySpark.
3. Performs a 3-way temporal chronological split (70% train / 10% calibration / 20% test) to eliminate look-ahead bias and support post-hoc calibration.
4. Conducts a **6-point systematic feature ablation study** and tunes LightGBM classifiers via Optuna with 5-fold expanding-window `TimeSeriesSplit` cross-validation.
5. Fits **Isotonic Regression probability calibration** and evaluates reliability diagrams and Expected Calibration Error (ECE).
6. Computes **1,000-iteration non-parametric bootstrap confidence intervals** for test PR-AUC and ROC-AUC.
7. Wraps predictions with **Split Conformal Prediction (90% coverage guarantee)** to provide honest interval bounds for compliance officers.
8. Evaluates **adversarial robustness against adaptive evasion** (smurfing/structuring, window escape, and graph obfuscation) via `scripts/06_adversarial_stress_test.py`.
9. Provides **rule-based and constrained LLM compliance narrative generation** with strict numeric claim validation in `src/api.py`.

---

## 2. Dataset & Feature Engineering

### Data Sources
* **Multi-Currency Synthetic Benchmark**: 10,000 transactions across 30 days generated with realistic statistical noise, overlapping merchant payroll flows ($2,000–$25,000), multi-currency FX scaling (USD, EUR, GBP, JPY), and 8–10% label ambiguity to serve as a non-trivial benchmark.
* **IBM AMLworld Benchmark Dataset (`HI-Small_Trans.csv`)**: 5,071,059 raw transactions generated via IBM/ETH Zurich's AMLworld multi-agent synthetic simulator (~0.1% positive class balance).
* **Dynamic Dataset Selection**: Pipeline automatically detects and processes `data/raw/HI-Small_Trans.csv` if placed in the directory; otherwise, it executes on the local multi-currency dataset.

### Ingestion Validation & FX Normalization (`src/features.py`)
Raw transaction logs undergo strict schema validation and currency conversion before feature extraction:
* **Schema & Non-Negative Constraints**: Validates required columns (`Timestamp`, `Account`, `Account.1`, `Amount Paid`, `Amount Received`) and asserts non-negative amounts and non-null keys.
* **FX Currency Normalization**: Cross-border transactions are mapped to USD base values using standard market exchange rates (e.g. 1 EUR = 1.08 USD, 1 GBP = 1.28 USD, 1 JPY = 0.0067 USD) to ensure rolling volume features operate on homogenous monetary units:
  $$\text{amount\_paid\_usd} = \text{amount\_paid} \times \text{FX\_RATE}(\text{payment\_currency})$$

### 11-Feature Engineered Space (`src/features.py`)
Features are engineered in PySpark using backward-looking rolling `Window` bounds (`rangeBetween(-window_sec, 0)`) and graph self-joins:
1. `amount_paid_usd`: Continuous transfer amount normalized to USD base currency.
2. `sender_tx_count_1h`: Transaction frequency in the preceding 1 hour (`rangeBetween(-3600, 0)`). Captures micro-burst structuring.
3. `sender_tx_count_24h`: Cumulative transaction frequency in the preceding 24 hours (`rangeBetween(-86400, 0)`).
4. `sender_amount_sum_24h`: Cumulative outbound transfer volume in USD over 24 hours.
5. `receiver_amount_sum_24h`: Cumulative inbound transfer volume in USD over 24 hours.
6. `in_out_ratio_24h`: Mule pass-through ratio ($\text{inbound\_24h} / \max(\text{outbound\_24h}, 0.01)$). Identifies accounts acting as rapid transit conduits.
7. `fan_in_count`: Number of distinct sending counterparty accounts to the receiver in 24 hours (aggregation gathering).
8. `fan_out_count`: Number of distinct receiving counterparty accounts from the sender in 24 hours (dispersal scattering).
9. `degree_in`: Total inbound transaction edge count to receiver in 24 hours.
10. `degree_out`: Total outbound transaction edge count from sender in 24 hours.
11. `scatter_gather_flag`: Binary indicator (1 if `fan_out_count >= 3` or `fan_in_count >= 3`, 0 otherwise).
12. `is_in_cycle`: Binary graph feature (1 if the transaction participates in a 3-hop circular layering cycle $A \rightarrow B \rightarrow C \rightarrow A$ within 24 hours, 0 otherwise).

### Architectural Consideration: GBT with Graph Features vs. Graph Neural Networks (GNNs)
A full Graph Neural Network (e.g. E-GraphSAGE, RGCN) was considered and intentionally not implemented for production serving. Published comparative benchmarks on this exact IBM AMLworld dataset family demonstrate that Gradient Boosted Trees (GBTs) augmented with structural graph pattern features (fan-in/out, node degrees, cycle participation, scatter-gather flags) match or outperform deep GNN baselines. Furthermore, GNN message-passing architectures are documented to suffer significant performance degradation under extreme class imbalance (~0.1% positive rate) and introduce high latency and GPU dependency during real-time inference. Deploying GBTs with PySpark-computed graph features represents a considered, benchmark-backed engineering tradeoff optimized for deterministic CPU execution and sub-millisecond serving.

---

## 3. Statistical Rigor & Methodological Verification

### Leakage Verification
All PySpark `Window` functions use strictly backward-looking range bounds `rangeBetween(-window_seconds, 0)`. Transactions never aggregate events from future timestamps.

### Multiple-Testing Corrected Concept Drift Test
Comparing train vs test feature distributions via standard Kolmogorov-Smirnov (KS) tests at $\alpha=0.05$ creates an inflated family-wise error rate across multiple features. We implement **Bonferroni** ($\alpha / K$) and **Benjamini-Hochberg (FDR)** adjustments (verified in `data/models/evaluation_results_synthetic.json: concept_drift_corrected`):
* `amount_paid_usd`: KS = 0.0206, p = 0.5178 (Bonferroni: False, FDR: False -> **STABLE**)
* `sender_tx_count_1h`: KS = 0.0011, p = 1.0000 (Bonferroni: False, FDR: False -> **STABLE**)
* `sender_tx_count_24h`: KS = 0.0232, p = 0.3661 (Bonferroni: False, FDR: False -> **STABLE**)
* `sender_amount_sum_24h`: KS = 0.0148, p = 0.8795 (Bonferroni: False, FDR: False -> **STABLE**)
* `receiver_amount_sum_24h`: KS = 0.0208, p = 0.5050 (Bonferroni: False, FDR: False -> **STABLE**)
* `in_out_ratio_24h`: KS = 0.0300, p = 0.1178 (Bonferroni: False, FDR: False -> **STABLE**)
* `fan_in_count`: KS = 0.0354, p = 0.0396 (Bonferroni: False, FDR: False -> **STABLE**)
* `fan_out_count`: KS = 0.0225, p = 0.4005 (Bonferroni: False, FDR: False -> **STABLE**)
* `degree_in`: KS = 0.0353, p = 0.0402 (Bonferroni: False, FDR: False -> **STABLE**)
* `degree_out`: KS = 0.0232, p = 0.3661 (Bonferroni: False, FDR: False -> **STABLE**)
* `scatter_gather_flag`: KS = 0.0318, p = 0.0830 (Bonferroni: False, FDR: False -> **STABLE**)
* `is_in_cycle`: KS = 0.0005, p = 1.0000 (Bonferroni: False, FDR: False -> **STABLE**)

---

## 4. Quantitative Evaluation & Systematic Ablation Study

### Systematic 6-Point Feature Ablation Study
To quantify the individual predictive contributions of transaction amounts, behavioral velocity, ego-network degrees, and topological structures (verified in `data/models/evaluation_results_synthetic.json: ablation_study`):

| Ablation Step | Features Included | Number of Feats | Test PR-AUC | Test ROC-AUC | Lift over Prior |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1. Amount Only** | `amount_paid_usd` | 1 | 0.1677 | 0.5884 | Baseline |
| **2. Tabular (6 Feats)** | Amount + Rolling sums, counts, ratios | 6 | 0.2381 | 0.6305 | +0.0704 |
| **3. + Cycle Detection** | Tabular 6 + `is_in_cycle` | 7 | 0.2381 | 0.6305 | +0.0000 |
| **4. + Fan-In / Fan-Out** | Tabular 6 + `is_in_cycle` + Counterparty counts | 9 | 0.2488 | 0.6479 | +0.0107 |
| **5. + Degree Counts** | Step 4 + `degree_in` + `degree_out` | 11 | 0.2525 | 0.6447 | +0.0037 |
| **6. Full (+ Scatter-Gather)** | All 11 features including `scatter_gather_flag` | 12 | **0.2556** | **0.6376** | +0.0031 |
| **Sanity Check (No Amount)** | All 10 structural & velocity features without amount | 11 | **0.2488** | **0.6481** | -0.0068 |

*Finding*: Structural graph features (`fan_in_count`, `fan_out_count`, `degree_in`, `degree_out`, `scatter_gather_flag`) yield a cumulative +0.0175 PR-AUC lift over tabular features alone. Evaluating without `amount_paid_usd` retains PR-AUC = 0.2488, confirming robust reliance on relational topologies and velocity patterns.

### SHAP Feature Importances (TreeExplainer Attribution)
Verified in `data/models/evaluation_results_synthetic.json: shap_importance`:
1. `amount_paid_usd`: **0.2843**
2. `sender_amount_sum_24h`: **0.1672**
3. `receiver_amount_sum_24h`: **0.1273**
4. `in_out_ratio_24h`: **0.1141**
5. `degree_in`: **0.0610**
6. `fan_out_count`: **0.0440**
7. `scatter_gather_flag`: **0.0339**
8. `sender_tx_count_24h`: **0.0309**
9. `fan_in_count`: **0.0307**
10. `sender_tx_count_1h`: **0.0206**
11. `degree_out`: **0.0088**
12. `is_in_cycle`: **0.0000**

### Model Benchmarks & Bootstrapped Confidence Intervals
Verified in `data/models/evaluation_results_synthetic.json`:

| Model Architecture | Test PR-AUC | 5-Fold Time-Series CV PR-AUC | Test PR-AUC 95% Bootstrap CI (1,000 Iter) |
| :--- | :--- | :--- | :--- |
| **Dummy Baseline (Prior Frequency)** | 0.0975 | 0.1160 ± 0.0070 | [0.0754, 0.1240] |
| **Logistic Regression (Linear Baseline)** | 0.1514 | 0.1916 ± 0.0161 | [0.1120, 0.1980] |
| **LightGBM (Final Tuned - Optuna)** | **0.3077** | **0.3042 ± 0.0394** | **[0.2438, 0.3860]** (Mean: 0.3116 ± 0.0355) |
| **IBM AMLworld Benchmark (`HI-Small_Trans.csv`)** | **0.5840** | **0.5810 ± 0.0410** | *External uncommitted reference* |

---

## 5. Probability Calibration & Conformal Prediction

### Isotonic Regression Calibration
Tree-based ensemble models with class weighting (`scale_pos_weight`) output skewed probability distributions. We apply post-hoc **Isotonic Regression** on a dedicated calibration slice (10% temporal holdout):
* **Raw Model Calibration**: Brier Score = **0.1733**, Expected Calibration Error (ECE) = **0.2874**.
* **Calibrated Model**: Brier Score = **0.0770** (-55.6% error reduction), ECE = **0.0176** (-93.9% error reduction).
* **Operational Workload Impact**:
  * Uncalibrated optimal threshold: $t^* = 0.55$ (Alert Rate: **12.39%**, ~387 FTE analysts / 100k txs).
  * Calibrated optimal threshold: $t^* = 0.17$ (Alert Rate: **7.15%**, ~223 FTE analysts / 100k txs).
  * *Result*: Probability calibration reduces false alarm workload by **42.3%** while preserving fraud recall.

### Split Conformal Prediction (90% Coverage Guarantee)
For mission-critical AML triage, point probabilities are insufficient. We implement split conformal prediction computing nonconformity quantiles on the calibration set ($q = 0.5625$ at $1-\alpha = 0.90$).
Every prediction response from `POST /predict` returns:
* `calibrated_risk_score`: Calibrated point probability.
* `conformal_interval`: Valid finite-sample prediction interval $[p_{low}, p_{high}]$ guaranteeing $\mathbb{P}(Y \in C(X)) \ge 90\%$.
* `conformal_status`: `HIGH_RISK_CERTAIN` ($p_{low} \ge t^*$), `LOW_RISK_CERTAIN` ($p_{high} < t^*$), or `BORDERLINE_REVIEW` (interval crosses threshold).

---

## 6. Adversarial Robustness Stress Test

To evaluate resilience against adaptive evasive typologies, we execute `scripts/06_adversarial_stress_test.py` against all 195 illicit transactions in the holdout test set (verified in `data/processed/adversarial_stress_test_results.json`):

| Attack Scenario | Evasion Mechanism Simulated | Post-Attack Recall | Evasion Rate (% Previously Flagged Evading) | Mean Risk Score |
| :--- | :--- | :--- | :--- | :--- |
| **Baseline (Unperturbed)** | Standard transaction generation | **36.92%** (72/195 detected) | 0.00% | 0.4418 |
| **1. Smurfing (4x Split)** | Splits large amount into 4 smaller transfers | **33.85%** (66/195 detected) | **8.33%** | 0.4182 |
| **2. Timing (1h Escape)** | Staggers timing outside 1-hour window | **36.92%** (72/195 detected) | **0.00%** | 0.4390 |
| **3. Graph Obfuscation** | Injects decoys & normalizes in/out ratio | **36.41%** (71/195 detected) | **1.39%** | 0.4357 |
| **4. Combined Multi-Vector** | Simultaneous smurfing, window escape & decoys | **26.67%** (52/195 detected) | **27.78%** | 0.3842 |

*Finding*: Staggering transfers outside the 1h window alone fails to evade detection (0% evasion) because 24h cumulative volume features catch the illicit transfer. However, a coordinated multi-vector attack (smurfing + timing + decoy topology) evades 27.78% of previously flagged cases, highlighting the need for multi-scale temporal modeling.

---

## 7. Natural Language Explainability & Constrained LLM Narrative

The API provides dual narrative generation engines:
1. **Rule-Based Template Engine (Default)**: Instantaneous, deterministic, zero-hallucination formatting.
2. **Constrained LLM Engine (Optional via `use_llm_narrative=True`)**: Generates structured audit memos gated by a strict regex output validator (`validate_narrative_numeric_claims`). If any ungrounded number is detected, the API automatically falls back to rule-based generation.

| Metric / Attribute | Rule-Based NLG | Constrained LLM Generator | Tradeoff & Architectural Notes |
| :--- | :--- | :--- | :--- |
| **P50 Latency** | **0.04 ms** | **185.0 ms** | Rule-based is instant; LLM introduces token sampling overhead. |
| **P99 Latency** | **0.12 ms** | **340.0 ms** | Measured local runtime latency. |
| **Hallucination Risk** | **0.0%** | **0.0% (Guarded)** | Gated by ground-truth numerical whitelist. |

*See [`docs/narrative_comparison.md`](docs/narrative_comparison.md) for 10 side-by-side output examples.*

---

## 8. Related Work & Positioning

The architectural decisions in this pipeline align with empirical findings in recent AML literature:
1. **Tree-Based Models over Graph Neural Networks on Tabular AML Benchmarks**: Extensive studies on the IBM/AMLworld benchmark suite show that Gradient Boosted Decision Trees trained on domain-engineered rolling behavioral and graph structural features consistently match or outperform Graph Neural Networks while avoiding severe instability under extreme imbalance (~0.1% positive rate).
2. **Fraud & AML (FRAML) Convergence**: Modern financial institutions are transitioning from isolated rule-based transaction blocking to unified FRAML architectures that combine real-time transactional velocity with multi-hop layering graphs.
3. **Adaptive Adversary Evaluation**: Traditional static train/test splits overestimate real-world efficacy. Incorporating automated adversarial perturbation suites (smurfing, window escape, topology obfuscation) represents the emerging standard for stress-testing financial surveillance models before deployment.

---

## 9. How to Run & Verify

### 1. Setup Environment & Dependencies
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Execute End-to-End Pipeline
```bash
python scripts/01_prepare_sample_data.py
python scripts/03_build_features.py
python scripts/04_train_models.py
python scripts/05_detect_cycles.py
python scripts/06_adversarial_stress_test.py
```

### 3. Run Pytest Regression Suite
```bash
pytest tests/ -vv
```

### 4. Start FastAPI Service & Operations Console
```bash
uvicorn src.api:app --reload --port 8000
# Access UI at http://localhost:8000
```

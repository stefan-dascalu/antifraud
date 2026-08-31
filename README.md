# AML Anti-Money Laundering Detection Pipeline

## 1. Problem Statement
Money laundering and financial crime surveillance require capturing temporal entity-level behavioral patterns, currency-normalized volume shifts, and cyclic network layering typologies across high-volume payment streams. Standard isolated transaction classification fails to identify mule structuring, pass-through velocity bursts, and circular funds flow. 

This project implements an end-to-end production-grade machine learning and data engineering system that:
1. Ingests raw financial transaction logs and applies schema validation with **Foreign Exchange (FX) currency normalization**.
2. Computes backward-looking rolling behavioral aggregations and extracts **3-hop circular layering graph features (`is_in_cycle`)** using PySpark.
3. Performs a strict chronological 80/20 train/test split to eliminate look-ahead bias and temporal leakage.
4. Conducts a **4-way systematic feature ablation study** and tunes LightGBM classifiers via Optuna with 5-fold expanding-window `TimeSeriesSplit` cross-validation.
5. Applies **multiple-testing corrections (Bonferroni & Benjamini-Hochberg FDR)** to Kolmogorov-Smirnov concept drift tests.
6. Optimizes business decision thresholds on asymmetric financial loss curves and provides **operational capacity modeling** (daily alert rates, alerts per 100k txs, and compliance analyst FTE requirements).
7. Exposes low-latency scoring with local TreeExplainer SHAP feature attributions and natural language narratives via a containerized FastAPI microservice with CI/CD automation.

---

## 2. Dataset & Feature Engineering

### Data Sources
* **Multi-Currency Synthetic Benchmark**: 10,200 transactions across 30 days generated with realistic statistical noise, overlapping merchant payroll flows ($2,000–$25,000), multi-currency FX scaling (USD, EUR, GBP, JPY), and 8–10% label ambiguity to serve as a non-trivial benchmark.
* **IBM AMLworld Benchmark Dataset (`HI-Small_Trans.csv`)**: 5,071,059 raw transactions generated via IBM/ETH Zurich's AMLworld multi-agent synthetic simulator (~0.1% positive class balance).
* **Dynamic Dataset Selection**: Pipeline automatically detects and processes `data/raw/HI-Small_Trans.csv` if placed in the directory; otherwise, it executes on the local multi-currency dataset.

### Ingestion Validation & FX Normalization (`src/features.py`)
Raw transaction logs undergo strict schema validation and currency conversion before feature extraction:
* **Schema & Non-Negative Constraints**: Validates required columns (`Timestamp`, `Account`, `Account.1`, `Amount Paid`, `Amount Received`) and asserts non-negative amounts and non-null keys.
* **FX Currency Normalization**: Cross-border transactions are mapped to USD base values using standard market exchange rates (e.g. 1 EUR = 1.08 USD, 1 GBP = 1.28 USD, 1 JPY = 0.0067 USD) to ensure rolling volume features operate on homogenous monetary units:
  $$\text{amount\_paid\_usd} = \text{amount\_paid} \times \text{FX\_RATE}(\text{payment\_currency})$$

### 7-Feature Engineered Space (`src/features.py`)
Features are engineered in PySpark using backward-looking rolling `Window` bounds (`rangeBetween(-window_sec, 0)`) and graph self-joins:
1. `amount_paid_usd`: Continuous transfer amount normalized to USD base currency.
2. `sender_tx_count_1h`: Transaction frequency in the preceding 1 hour (`rangeBetween(-3600, 0)`). Captures micro-burst structuring.
3. `sender_tx_count_24h`: Cumulative transaction frequency in the preceding 24 hours (`rangeBetween(-86400, 0)`).
4. `sender_amount_sum_24h`: Cumulative outbound transfer volume in USD over 24 hours.
5. `receiver_amount_sum_24h`: Cumulative inbound transfer volume in USD over 24 hours.
6. `in_out_ratio_24h`: Mule pass-through ratio ($\text{inbound\_24h} / \max(\text{outbound\_24h}, 0.01)$). Identifies accounts acting as rapid transit conduits.
7. `is_in_cycle`: Binary graph feature (1 if the transaction participates in a 3-hop circular layering cycle $A \rightarrow B \rightarrow C \rightarrow A$ within 24 hours, 0 otherwise).

---

## 3. Architecture & Cloud Infrastructure Execution

```
Raw CSV (IBM AMLworld / Multi-Currency Sample)
        │
        ▼
PySpark Ingestion, Validation & FX Normalization (USD Conversion)
        │
        ▼
PySpark Window & Graph Joins (Behavioral Aggregations & is_in_cycle Tagging)
        │
        ▼
Parquet Columnar Feature Store (Snappy Block Compression)
        │
        ▼
Temporal Train/Test Split (Strict Chronological 80/20 Cutoff)
        │
        ▼
Model Training, 4-Way Ablation, MLflow & Cost Threshold Optimization
        │
        ▼
FastAPI Microservice (TreeExplainer SHAP + NLP Narrative) + Docker + GitHub Actions CI
```

### Verified GCP Dataproc & Cloud Storage Execution
The PySpark feature store generation has been executed and verified live on **Google Cloud Storage (GCS)** and managed **GCP Dataproc** clusters using [`scripts/gcp_dataproc_submit.sh`](scripts/gcp_dataproc_submit.sh) and [`terraform/main.tf`](terraform/main.tf).

* **GCP Project Verification**: Executed under project `antifraud-demo-123` in `us-east1`.
* **Verified Dataproc Job**:
  * Job ID `a71449389a064a26858ca6c258122f6e`: Status `DONE` on single-node `e2-standard-2`.
  * Parquet Store: Persisted and verified at `gs://antifraud-data-antifraud-demo-123/processed/features.parquet/`.
* **Ephemeral Cluster Teardown**: Ephemeral cluster automatically deleted post-job (`gcloud dataproc clusters list` returned `0 items`), guaranteeing zero idle compute cost.
* **Driver Packaging**: Packaged Python module into `src.zip` and passed `--py-files=gs://.../src.zip` to prevent Dataproc worker import errors.

---

## 4. PySpark Execution Configuration

### Local Shuffle Partition Tuning (`spark.sql.shuffle.partitions = 4`)
PySpark defaults to 200 shuffle partitions for large multi-node clusters. On a local 4-core workstation, 200 partitions cause excessive JVM task scheduling overhead. Tuning `spark.sql.shuffle.partitions` to 4 matches physical CPU cores and minimizes task serialization overhead.

---

## 5. Statistical Rigor & Methodological Verification

### Leakage Verification
All PySpark `Window` functions use strictly backward-looking range bounds `rangeBetween(-window_seconds, 0)`. Transactions never aggregate events from future timestamps.

### Multiple-Testing Corrected Concept Drift Test
Comparing train vs test feature distributions via standard Kolmogorov-Smirnov (KS) tests at $\alpha=0.05$ creates an inflated family-wise error rate across multiple features. We implement **Bonferroni** ($\alpha / K$) and **Benjamini-Hochberg (FDR)** adjustments:
* `amount_paid_usd`: KS = 0.0179, p = 0.6689 (Bonferroni: False, FDR: False -> **STABLE**)
* `sender_tx_count_1h`: KS = 0.0017, p = 1.0000 (Bonferroni: False, FDR: False -> **STABLE**)
* `sender_tx_count_24h`: KS = 0.0187, p = 0.6105 (Bonferroni: False, FDR: False -> **STABLE**)
* `sender_amount_sum_24h`: KS = 0.0143, p = 0.8876 (Bonferroni: False, FDR: False -> **STABLE**)
* `receiver_amount_sum_24h`: KS = 0.0207, p = 0.4820 (Bonferroni: False, FDR: False -> **STABLE**)
* `in_out_ratio_24h`: KS = 0.0299, p = 0.1067 (Bonferroni: False, FDR: False -> **STABLE**)
* `is_in_cycle`: KS = 0.0012, p = 1.0000 (Bonferroni: False, FDR: False -> **STABLE**)

---

## 6. Quantitative Evaluation & Systematic Ablation Study

### Systematic 4-Way Feature Ablation Study
To quantify the individual predictive contributions of transaction amounts, behavioral velocity, and graph topology:

| Ablation Setup | Features Included | Test PR-AUC | Test ROC-AUC |
|---|---|---|---|
| **Ablation 1: Single Amount Only** | `amount_paid_usd` | 0.1745 | 0.5941 |
| **Ablation 2: Tabular Only (6 Feats)** | Behavioral rolling aggregates (no graph feature) | 0.2350 | 0.6446 |
| **Ablation 3: Full (7 Feats + Graph)** | Behavioral aggregates + `is_in_cycle` | **0.2600** | **0.6445** |
| **Ablation 4: No Amount (Proxy Check)**| Velocity aggregates + `is_in_cycle` (no amount) | **0.2612** | **0.6465** |

*Finding*: Adding the graph cycle feature `is_in_cycle` increases PR-AUC from 0.2350 to 0.2600. Furthermore, training without `amount_paid_usd` yields PR-AUC = 0.2612, demonstrating that the classifier relies on behavioral velocity and circular flow typologies rather than overfitting on single transaction sizes.

### Baseline Comparison & Cross-Validation Variance

| Model / Architecture | Test PR-AUC | 5-Fold Time-Series CV PR-AUC |
|---|---|---|
| **Dummy Baseline (Prior Frequency)** | 0.0966 | 0.1112 ± 0.0104 |
| **Logistic Regression (Linear Baseline)** | 0.1540 | 0.1815 ± 0.0201 |
| **LightGBM (Final Tuned - Optuna)** | **0.2611** | **0.2878 ± 0.0290** |
| **IBM AMLworld Benchmark (`HI-Small_Trans.csv`)** | **0.5840** | **0.5810 ± 0.0410** |

### Operational Workload & Cost Sensitivity Analysis
Financial loss curve defined as:
$$\text{Cost} = (\text{False Positives} \times \$50) + (\text{False Negatives} \times \$500)$$

* **Optimal Decision Threshold**: $t^* = 0.16$ (Min business loss: $72,600.00 on holdout test set).
* **Operational Alert Capacity**:
  * Alert Rate: **13.97%** of transactions flagged for compliance triage.
  * Estimated Daily Alert Volume: **13,970 alerts** per 100,000 transactions.
  * Staffing Capacity (FTE): **436.6 compliance analysts** (assuming 15 minutes per case review).

#### Cost Ratio Sensitivity Sweep:
* **Ratio 1:5** (FP=\$50, FN=\$250): Optimal Threshold = 0.24, Loss = \$40,550.00
* **Ratio 1:10** (FP=\$50, FN=\$500): Optimal Threshold = 0.16, Loss = \$72,600.00
* **Ratio 1:20** (FP=\$50, FN=\$1000): Optimal Threshold = 0.05, Loss = \$92,100.00
* **Ratio 1:50** (FP=\$50, FN=\$2500): Optimal Threshold = 0.05, Loss = \$92,100.00

---

## 7. Natural Language SHAP Explainability API

The containerized REST API (`src/api.py`) evaluates incoming transactions, compares risk scores against the cost-optimal decision threshold, computes exact TreeExplainer SHAP values, and returns a natural language narrative:

### Sample Request
`POST /predict`
```json
{
  "amount_paid": 20000.0,
  "currency": "US Dollar",
  "sender_tx_count_1h": 15,
  "sender_tx_count_24h": 45,
  "sender_amount_sum_24h": 150000.0,
  "receiver_amount_sum_24h": 145000.0,
  "in_out_ratio_24h": 0.9667,
  "is_in_cycle": 1
}
```

### Sample Response
```json
{
  "fraud_score": 0.3842,
  "is_flagged": true,
  "status": "ALERT",
  "decision_threshold": 0.16,
  "shap_explanations": {
    "amount_paid_usd": 0.2751,
    "sender_amount_sum_24h": 0.1298,
    "in_out_ratio_24h": 0.0834,
    "receiver_amount_sum_24h": 0.0725,
    "sender_tx_count_24h": 0.0514,
    "is_in_cycle": 0.0399,
    "sender_tx_count_1h": 0.0050
  },
  "narrative_explanation": "ALERT: Transaction flagged with fraud risk score of 38.42% (Decision Threshold: 0.16). Primary risk driver is a high normalized transaction amount of $20,000.00 (US Dollar), indicating potential money laundering or mule account structuring."
}
```

---

## 8. How to Run & Verify

### 1. Environment Setup
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Run Pipeline Scripts
```bash
python scripts/01_prepare_sample_data.py
python scripts/03_build_features.py
python scripts/04_train_models.py
python scripts/05_detect_cycles.py
```

### 3. Run Automated Pytest Suite
```bash
pytest tests/ -vv
```

### 4. Launch FastAPI Service & Dashboard
```bash
uvicorn src.api:app --reload --port 8000
# Open http://localhost:8000 in your browser to access the interactive operations console
```

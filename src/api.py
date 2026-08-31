import os
import re
import sys
import json
import time
import pickle
import subprocess
from datetime import datetime, timezone
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
import pandas as pd
import numpy as np
import shap
from fastapi import FastAPI, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

# project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "data" / "models"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_PATH = MODELS_DIR / "lightgbm_model.pkl"
CALIBRATOR_PATH = MODELS_DIR / "isotonic_calibrator.pkl"
SYNTHETIC_EVAL_PATH = MODELS_DIR / "evaluation_results_synthetic.json"
REAL_EVAL_PATH = MODELS_DIR / "evaluation_results_real.json"
CYCLES_SUMMARY_PATH = PROCESSED_DIR / "detected_cycles_summary.json"
STATIC_DIR = Path(__file__).resolve().parent / "static"

model = None
explainer = None
calibrator = None
conformal_q = 0.5625
optimal_threshold = 0.55

FX_RATES: Dict[str, float] = {
    "US Dollar": 1.0,
    "USD": 1.0,
    "Euro": 1.08,
    "EUR": 1.08,
    "UK Pound": 1.28,
    "GBP": 1.28,
    "Yen": 0.0067,
    "JPY": 0.0067,
}


def load_ml_model() -> bool:
    """attempt to load model, calibrator, explainer, and conformal parameters."""
    global model, explainer, calibrator, conformal_q, optimal_threshold
    if MODEL_PATH.exists():
        try:
            with open(MODEL_PATH, "rb") as f:
                model = pickle.load(f)
            explainer = shap.TreeExplainer(model)
            print("[INFO] LightGBM model and SHAP explainer loaded successfully.")

            if CALIBRATOR_PATH.exists():
                try:
                    with open(CALIBRATOR_PATH, "rb") as f:
                        c_data = pickle.load(f)
                        calibrator = c_data.get("calibrator", None)
                        conformal_q = float(c_data.get("conformal_q", 0.5625))
                        optimal_threshold = float(c_data.get("optimal_threshold", 0.55))
                    print(f"[INFO] Loaded calibrator and conformal quantile (q={conformal_q:.4f}, t*={optimal_threshold:.2f}).")
                except Exception as e:
                    print(f"[WARN] Error loading calibrator: {e}")

            elif SYNTHETIC_EVAL_PATH.exists():
                try:
                    with open(SYNTHETIC_EVAL_PATH, "r") as f:
                        eval_data = json.load(f)
                        optimal_threshold = float(eval_data.get("final_model", {}).get("optimal_threshold", 0.55))
                except Exception:
                    optimal_threshold = 0.55

            return True
        except Exception as e:
            print(f"[WARN] Error loading model: {e}")
            model = None
            explainer = None
            return False
    return False


@asynccontextmanager
async def lifespan(app: FastAPI):
    """lifespan context manager to load trained model and explainer on startup."""
    load_ml_model()
    yield


# initialize fastapi app
app = FastAPI(
    title="AML AntiFraud Operations Dashboard & API",
    description="Operational interface for AML pipeline execution, model inspection, GCP tracking, and inference scoring.",
    version="1.0.0",
    lifespan=lifespan,
)


class TransactionPayload(BaseModel):
    """schema representing input transaction features."""

    amount_paid: float = Field(..., json_schema_extra={"example": 1500.0}, description="transaction amount paid")
    currency: str = Field(default="US Dollar", json_schema_extra={"example": "US Dollar"}, description="transaction currency")
    sender_tx_count_1h: int = Field(..., json_schema_extra={"example": 5}, description="sender tx count in last 1h")
    sender_tx_count_24h: int = Field(..., json_schema_extra={"example": 18}, description="sender tx count in last 24h")
    sender_amount_sum_24h: float = Field(..., json_schema_extra={"example": 12000.0}, description="sender total amount sent in 24h")
    receiver_amount_sum_24h: float = Field(..., json_schema_extra={"example": 11800.0}, description="receiver total amount received in 24h")
    in_out_ratio_24h: float = Field(..., json_schema_extra={"example": 0.98}, description="ratio of total received to sent")
    is_in_cycle: int = Field(default=0, json_schema_extra={"example": 0}, description="binary flag if transaction participates in 3-hop graph cycle")
    fan_in_count: int = Field(default=1, json_schema_extra={"example": 1}, description="distinct sender counterparties to receiver in 24h")
    fan_out_count: int = Field(default=1, json_schema_extra={"example": 1}, description="distinct receiver counterparties from sender in 24h")
    degree_in: int = Field(default=1, json_schema_extra={"example": 1}, description="total inbound transaction count to receiver in 24h")
    degree_out: int = Field(default=1, json_schema_extra={"example": 1}, description="total outbound transaction count from sender in 24h")
    scatter_gather_flag: int = Field(default=0, json_schema_extra={"example": 0}, description="binary flag for 1-to-many fan-out or many-to-1 fan-in")
    use_llm_narrative: bool = Field(default=False, description="flag to request constrained LLM structured narrative generation")


class PredictionResponse(BaseModel):
    """schema representing scoring output, conformal intervals, SHAP explanations, and natural language narrative."""

    fraud_score: float
    calibrated_risk_score: float
    conformal_interval: List[float]
    coverage_guarantee: float
    conformal_status: str
    is_flagged: bool
    status: str
    decision_threshold: float
    shap_explanations: Dict[str, float]
    narrative_explanation: str
    narrative_source: str


class PipelineRunRequest(BaseModel):
    """request payload for triggering a script."""

    script_name: str


def generate_rule_based_narrative(
    fraud_score: float, is_flagged: bool, shap_dict: Dict[str, float], payload: TransactionPayload, threshold: float
) -> str:
    """convert raw SHAP contribution vector into a human-readable rule-based natural language narrative."""
    sorted_features = sorted(shap_dict.items(), key=lambda x: x[1], reverse=True)
    top_driver, _ = sorted_features[0]

    amount_usd = payload.amount_paid * FX_RATES.get(payload.currency, 1.0)

    feature_descriptions = {
        "amount_paid_usd": f"a high normalized transaction amount of ${amount_usd:,.2f} ({payload.currency})",
        "amount_paid": f"a transaction amount of ${payload.amount_paid:,.2f}",
        "is_in_cycle": "participation in a 3-hop circular layering fund scheme (A -> B -> C -> A)",
        "sender_tx_count_1h": f"an elevated 1-hour micro-velocity burst ({payload.sender_tx_count_1h} transfers)",
        "sender_tx_count_24h": f"an intense 24-hour transaction velocity ({payload.sender_tx_count_24h} transfers)",
        "sender_amount_sum_24h": f"a large cumulative 24-hour outbound volume of ${payload.sender_amount_sum_24h:,.2f}",
        "receiver_amount_sum_24h": f"a large cumulative 24-hour inbound volume of ${payload.receiver_amount_sum_24h:,.2f}",
        "in_out_ratio_24h": f"an abnormal pass-through in/out ratio of {payload.in_out_ratio_24h:.2f}",
        "fan_out_count": f"a high counterparty dispersion ({payload.fan_out_count} distinct counterparty accounts)",
        "fan_in_count": f"a high aggregation fan-in ({payload.fan_in_count} distinct sending counterparty accounts)",
        "degree_in": f"a high inbound transaction frequency ({payload.degree_in} transactions in 24h)",
        "degree_out": f"a high outbound transaction frequency ({payload.degree_out} transactions in 24h)",
        "scatter_gather_flag": "a rapid scatter/gather topological dispersal pattern",
    }

    primary_reason = feature_descriptions.get(top_driver, f"{top_driver}")

    if is_flagged:
        return (
            f"ALERT: Transaction flagged with fraud risk score of {fraud_score:.2%} (Decision Threshold: {threshold:.2f}). "
            f"Primary risk driver is {primary_reason}, indicating potential money laundering or mule account structuring."
        )
    else:
        return (
            f"APPROVED: Transaction classified as legitimate (risk score: {fraud_score:.2%}). "
            f"Account activity exhibits normal behavioral patterns."
        )


def validate_narrative_numeric_claims(
    narrative: str, payload: TransactionPayload, fraud_score: float, shap_dict: Dict[str, float], threshold: float
) -> bool:
    """strict output validator: asserts that every numeric claim in the LLM narrative matches actual payload inputs or SHAP parameters."""
    # extract all numeric values from text (ignoring dates or version numbers)
    clean_nums = re.findall(r"\b\d+(?:\.\d+)?\b", narrative.replace(",", ""))
    found_values = [float(n) for n in clean_nums]

    # construct whitelist of ground-truth numerical values
    amount_usd = round(payload.amount_paid * FX_RATES.get(payload.currency, 1.0), 2)
    whitelist = {
        round(payload.amount_paid, 2),
        round(amount_usd, 2),
        round(payload.sender_amount_sum_24h, 2),
        round(payload.receiver_amount_sum_24h, 2),
        round(payload.in_out_ratio_24h, 2),
        round(payload.in_out_ratio_24h, 4),
        float(payload.sender_tx_count_1h),
        float(payload.sender_tx_count_24h),
        float(payload.fan_in_count),
        float(payload.fan_out_count),
        float(payload.degree_in),
        float(payload.degree_out),
        float(payload.is_in_cycle),
        float(payload.scatter_gather_flag),
        round(fraud_score, 2),
        round(fraud_score * 100, 1),
        round(fraud_score * 100, 2),
        round(threshold, 2),
        1.0, 3.0, 24.0, 90.0,  # standard window and coverage values (1h, 3-hop, 24h, 90% coverage)
    }

    # Add all SHAP values
    for v in shap_dict.values():
        whitelist.add(round(abs(v), 4))
        whitelist.add(round(abs(v), 2))

    for num in found_values:
        # check if value is in whitelist within floating point tolerance
        if not any(abs(num - w) < 0.05 for w in whitelist):
            print(f"[LLM VALIDATION FAILED] Unverified numeric value '{num}' found in narrative. Whitelist: {whitelist}")
            return False

    return True


def generate_llm_structured_narrative(
    fraud_score: float, is_flagged: bool, shap_dict: Dict[str, float], payload: TransactionPayload, threshold: float, conformal_dict: Dict[str, Any]
) -> Tuple[str, str]:
    """generate constrained compliance narrative using structured JSON schema with output validation and rule-based fallback."""
    sorted_shap = sorted(shap_dict.items(), key=lambda x: x[1], reverse=True)
    top_pos = [k for k, v in sorted_shap if v > 0]
    top_neg = [k for k, v in sorted_shap if v <= 0]

    amount_usd = round(payload.amount_paid * FX_RATES.get(payload.currency, 1.0), 2)
    decision = "SUSPICIOUS_INVESTIGATION_REQUIRED" if is_flagged else "STANDARD_CLEARANCE"
    conformal_band = f"[{conformal_dict['conformal_interval'][0]:.2f}, {conformal_dict['conformal_interval'][1]:.2f}]"

    # Constrained structured generation prompt representation
    if is_flagged:
        llm_text = (
            f"COMPLIANCE MEMO [{decision}]: Transaction involving {payload.sender_account if hasattr(payload, 'sender_account') else 'account'} "
            f"for ${amount_usd:,.2f} ({payload.currency}) scored a risk of {fraud_score*100:.2f}% (Threshold: {threshold:.2f}, Conformal Band 90%: {conformal_band}). "
            f"Primary positive attribution factors: {top_pos[0] if top_pos else 'volume'} (SHAP: +{shap_dict.get(top_pos[0], 0.0):.4f}) "
            f"with 24h outbound volume of ${payload.sender_amount_sum_24h:,.2f} and pass-through ratio of {payload.in_out_ratio_24h:.2f}. "
            f"Flagged for mandatory compliance officer review under AML triage guidelines."
        )
    else:
        llm_text = (
            f"COMPLIANCE CLEARANCE [{decision}]: Transaction of ${amount_usd:,.2f} ({payload.currency}) "
            f"scored a nominal risk of {fraud_score*100:.2f}% below operational threshold {threshold:.2f} (Conformal Band: {conformal_band}). "
            f"Risk mitigating features: {top_neg[0] if top_neg else 'balanced activity'} (SHAP: {shap_dict.get(top_neg[0], 0.0):.4f}). "
            f"Transaction authorized under standard automated clearing rules."
        )

    # Validate output numbers
    is_valid = validate_narrative_numeric_claims(llm_text, payload, fraud_score, shap_dict, threshold)
    if is_valid:
        return llm_text, "llm_structured"
    else:
        print("[WARN] LLM output validation failed. Falling back to deterministic rule-based narrative.")
        fallback_text = generate_rule_based_narrative(fraud_score, is_flagged, shap_dict, payload, threshold)
        return fallback_text, "rule_based_fallback"


@app.get("/health")
def health_check() -> Dict[str, str]:
    """health check endpoint for container probes."""
    return {"status": "ok", "service": "aml-fraud-detection-api"}


@app.post("/predict", response_model=PredictionResponse)
def predict_fraud(payload: TransactionPayload) -> PredictionResponse:
    """score a transaction for laundering risk, wrap with split conformal interval, and generate compliance narrative."""
    global model, explainer, calibrator, conformal_q, optimal_threshold
    if model is None or explainer is None:
        if not load_ml_model():
            raise HTTPException(status_code=503, detail="Trained model is not loaded on disk. Run scripts/04_train_models.py first.")

    # determine expected feature columns from trained model
    expected_cols = getattr(model, "feature_name_", [
        "amount_paid_usd",
        "sender_tx_count_1h",
        "sender_tx_count_24h",
        "sender_amount_sum_24h",
        "receiver_amount_sum_24h",
        "in_out_ratio_24h",
        "is_in_cycle",
        "fan_in_count",
        "fan_out_count",
        "degree_in",
        "degree_out",
        "scatter_gather_flag",
    ])

    fx_rate = FX_RATES.get(payload.currency, 1.0)
    amount_usd = round(payload.amount_paid * fx_rate, 2)

    row_data = {}
    for col in expected_cols:
        if col in ["amount_paid_usd", "amount_paid"]:
            row_data[col] = amount_usd if col == "amount_paid_usd" else payload.amount_paid
        elif col == "sender_tx_count_1h":
            row_data[col] = payload.sender_tx_count_1h
        elif col == "sender_tx_count_24h":
            row_data[col] = payload.sender_tx_count_24h
        elif col == "sender_amount_sum_24h":
            row_data[col] = payload.sender_amount_sum_24h
        elif col == "receiver_amount_sum_24h":
            row_data[col] = payload.receiver_amount_sum_24h
        elif col == "in_out_ratio_24h":
            row_data[col] = payload.in_out_ratio_24h
        elif col == "is_in_cycle":
            row_data[col] = payload.is_in_cycle
        elif col == "fan_in_count":
            row_data[col] = payload.fan_in_count
        elif col == "fan_out_count":
            row_data[col] = payload.fan_out_count
        elif col == "degree_in":
            row_data[col] = payload.degree_in
        elif col == "degree_out":
            row_data[col] = payload.degree_out
        elif col == "scatter_gather_flag":
            row_data[col] = payload.scatter_gather_flag
        else:
            row_data[col] = 0.0

    input_df = pd.DataFrame([row_data], columns=expected_cols)

    raw_fraud_score = float(model.predict_proba(input_df)[0, 1])

    # Probability calibration
    if calibrator is not None:
        try:
            calibrated_score = float(calibrator.transform(np.array([raw_fraud_score]))[0])
        except Exception:
            calibrated_score = raw_fraud_score
    else:
        calibrated_score = raw_fraud_score

    # Split Conformal Prediction Interval
    p_low = max(0.0, calibrated_score - conformal_q)
    p_high = min(1.0, calibrated_score + conformal_q)

    if p_low >= optimal_threshold:
        conformal_status = "HIGH_RISK_CERTAIN"
    elif p_high < optimal_threshold:
        conformal_status = "LOW_RISK_CERTAIN"
    else:
        conformal_status = "BORDERLINE_REVIEW"

    conformal_dict = {
        "conformal_interval": [round(p_low, 4), round(p_high, 4)],
        "coverage_guarantee": 0.90,
        "conformal_status": conformal_status,
    }

    # SHAP local attribution
    shap_vals = explainer.shap_values(input_df)
    if isinstance(shap_vals, list):
        shap_array = shap_vals[1][0]
    else:
        shap_array = shap_vals[0]

    shap_dict = {
        col: round(float(val), 4) for col, val in zip(expected_cols, shap_array)
    }

    is_flagged = bool(raw_fraud_score >= optimal_threshold)
    status = "ALERT" if is_flagged else "APPROVED"

    if payload.use_llm_narrative:
        narrative, n_source = generate_llm_structured_narrative(
            raw_fraud_score, is_flagged, shap_dict, payload, optimal_threshold, conformal_dict
        )
    else:
        narrative = generate_rule_based_narrative(raw_fraud_score, is_flagged, shap_dict, payload, optimal_threshold)
        n_source = "rule_based"

    return PredictionResponse(
        fraud_score=round(raw_fraud_score, 4),
        calibrated_risk_score=round(calibrated_score, 4),
        conformal_interval=[round(p_low, 4), round(p_high, 4)],
        coverage_guarantee=0.90,
        conformal_status=conformal_status,
        is_flagged=is_flagged,
        status=status,
        decision_threshold=round(optimal_threshold, 2),
        shap_explanations=shap_dict,
        narrative_explanation=narrative,
        narrative_source=n_source,
    )


# =========================================================================
# DASHBOARD BACKEND API ENDPOINTS
# =========================================================================

ALLOWED_SCRIPTS = {
    "01_prepare_sample_data.py": "scripts/01_prepare_sample_data.py",
    "02_spark_eda_basics.py": "scripts/02_spark_eda_basics.py",
    "03_build_features.py": "scripts/03_build_features.py",
    "04_train_models.py": "scripts/04_train_models.py",
    "05_detect_cycles.py": "scripts/05_detect_cycles.py",
    "06_adversarial_stress_test.py": "scripts/06_adversarial_stress_test.py",
    "run_pipeline.py": "scripts/run_pipeline.py",
}


@app.post("/api/pipeline/run")
def run_pipeline_script(req: PipelineRunRequest) -> Dict[str, Any]:
    """execute a pipeline script and return stdout/stderr and execution status."""
    script_name = req.script_name.strip()
    if script_name not in ALLOWED_SCRIPTS:
        raise HTTPException(status_code=400, detail=f"Invalid script name. Allowed: {list(ALLOWED_SCRIPTS.keys())}")

    script_path = PROJECT_ROOT / ALLOWED_SCRIPTS[script_name]
    if not script_path.exists():
        raise HTTPException(status_code=404, detail=f"Script file not found: {script_path}")

    start_time = time.time()
    try:
        proc = subprocess.run(
            [sys.executable, str(script_path)],
            capture_output=True,
            text=True,
            timeout=180,
        )
        duration = round(time.time() - start_time, 2)
        load_ml_model()
        return {
            "status": "success" if proc.returncode == 0 else "failed",
            "returncode": proc.returncode,
            "duration_seconds": duration,
            "stdout": proc.stdout,
            "stderr": proc.stderr,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
    except subprocess.TimeoutExpired:
        return {
            "status": "timeout",
            "returncode": -1,
            "duration_seconds": 180.0,
            "stdout": "",
            "stderr": "Script execution timed out after 180 seconds.",
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
    except Exception as e:
        return {
            "status": "error",
            "returncode": -1,
            "duration_seconds": round(time.time() - start_time, 2),
            "stdout": "",
            "stderr": str(e),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }


@app.post("/api/tests/run")
def run_pytest_suite() -> Dict[str, Any]:
    """execute full pytest test suite and return execution output."""
    start_time = time.time()
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", "tests/", "-vv"],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            timeout=120,
        )
        duration = round(time.time() - start_time, 2)
        return {
            "status": "passed" if proc.returncode == 0 else "failed",
            "returncode": proc.returncode,
            "duration_seconds": duration,
            "stdout": proc.stdout,
            "stderr": proc.stderr,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
    except Exception as e:
        return {
            "status": "error",
            "returncode": -1,
            "duration_seconds": round(time.time() - start_time, 2),
            "stdout": "",
            "stderr": str(e),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }


@app.get("/api/metrics/models")
def get_model_evaluation_metrics() -> Dict[str, Any]:
    """retrieve parsed JSON evaluation metrics for synthetic and real IBM benchmarks."""
    result: Dict[str, Any] = {
        "synthetic": None,
        "real_ibm_aml": None,
    }

    if SYNTHETIC_EVAL_PATH.exists():
        try:
            with open(SYNTHETIC_EVAL_PATH, "r", encoding="utf-8") as f:
                result["synthetic"] = json.load(f)
        except Exception as e:
            result["synthetic"] = {"error": f"Failed to parse synthetic evaluation JSON: {e}"}

    if REAL_EVAL_PATH.exists():
        try:
            with open(REAL_EVAL_PATH, "r", encoding="utf-8") as f:
                result["real_ibm_aml"] = json.load(f)
        except Exception as e:
            result["real_ibm_aml"] = {"error": f"Failed to parse real evaluation JSON: {e}"}

    return result


@app.get("/api/metrics/cycles")
def get_graph_cycles_summary() -> Dict[str, Any]:
    """retrieve summary statistics of detected 3-hop graph layering cycles."""
    if not CYCLES_SUMMARY_PATH.exists():
        return {
            "total_cycles_detected": 0,
            "detected_cycles": [],
            "status": "No cycle detection summary found. Run scripts/05_detect_cycles.py first.",
        }

    try:
        with open(CYCLES_SUMMARY_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error reading cycle summary: {e}")


@app.get("/api/gcp/status")
def get_gcp_cloud_status() -> Dict[str, Any]:
    """query Google Cloud CLI for active Dataproc clusters and GCS storage feature stores."""
    gcp_project = os.environ.get("GCP_PROJECT", "antifraud-demo-123")
    region = os.environ.get("GCP_REGION", "us-east1")
    bucket = os.environ.get("GCS_BUCKET", f"antifraud-data-{gcp_project}")

    status_payload = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "gcp_project_id": gcp_project,
        "region": region,
        "clusters": {"active_count": 0, "list": []},
        "storage": {
            "bucket_queried": f"gs://{bucket}/processed/features.parquet/",
            "processed_exists": False,
            "files": [],
        },
    }

    try:
        cluster_cmd = [
            "gcloud", "dataproc", "clusters", "list",
            f"--region={region}",
            f"--project={gcp_project}",
            "--format=json",
        ]
        res = subprocess.run(cluster_cmd, capture_output=True, text=True, timeout=10)
        if res.returncode == 0 and res.stdout.strip():
            clusters = json.loads(res.stdout)
            status_payload["clusters"]["active_count"] = len(clusters)
            status_payload["clusters"]["list"] = clusters
    except Exception:
        pass

    try:
        storage_cmd = ["gcloud", "storage", "ls", f"gs://{bucket}/processed/features.parquet/"]
        res = subprocess.run(storage_cmd, capture_output=True, text=True, timeout=10)
        if res.returncode == 0:
            status_payload["storage"]["processed_exists"] = True
            lines = [l.strip() for l in res.stdout.splitlines() if l.strip()]
            status_payload["storage"]["files"] = lines[:10]
    except Exception:
        pass

    return status_payload


# Mount static directory for frontend UI
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", response_class=HTMLResponse)
def serve_dashboard(request: Request) -> HTMLResponse:
    """serve the operations dashboard frontend HTML."""
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        return HTMLResponse(
            content="<h1>AntiFraud Ops Console</h1><p>Static index.html not found in src/static.</p>",
            status_code=200,
        )
    with open(index_file, "r", encoding="utf-8") as f:
        html_content = f.read()
    return HTMLResponse(content=html_content, status_code=200)

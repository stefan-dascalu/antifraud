import os
import sys
import json
import time
import pickle
import subprocess
from datetime import datetime, timezone
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Dict, Any, List, Optional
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
SYNTHETIC_EVAL_PATH = MODELS_DIR / "evaluation_results_synthetic.json"
REAL_EVAL_PATH = MODELS_DIR / "evaluation_results_real.json"
CYCLES_SUMMARY_PATH = PROCESSED_DIR / "detected_cycles_summary.json"
STATIC_DIR = Path(__file__).resolve().parent / "static"

model = None
explainer = None
optimal_threshold = 0.16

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
    """attempt to load model and explainer if available."""
    global model, explainer, optimal_threshold
    if MODEL_PATH.exists():
        try:
            with open(MODEL_PATH, "rb") as f:
                model = pickle.load(f)
            explainer = shap.TreeExplainer(model)
            print("[INFO] LightGBM model and SHAP explainer loaded successfully.")

            if SYNTHETIC_EVAL_PATH.exists():
                try:
                    with open(SYNTHETIC_EVAL_PATH, "r") as f:
                        eval_data = json.load(f)
                        optimal_threshold = float(eval_data.get("final_model", {}).get("optimal_threshold", 0.16))
                except Exception:
                    optimal_threshold = 0.16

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


class PredictionResponse(BaseModel):
    """schema representing scoring output, SHAP explanations, and natural language narrative."""

    fraud_score: float
    is_flagged: bool
    status: str
    decision_threshold: float
    shap_explanations: Dict[str, float]
    narrative_explanation: str


class PipelineRunRequest(BaseModel):
    """request payload for triggering a script."""

    script_name: str


def generate_narrative_explanation(
    fraud_score: float, is_flagged: bool, shap_dict: Dict[str, float], payload: TransactionPayload
) -> str:
    """convert raw SHAP contribution vector into a human-readable natural language narrative."""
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
    }

    primary_reason = feature_descriptions.get(top_driver, f"{top_driver}")

    if is_flagged:
        return (
            f"ALERT: Transaction flagged with fraud risk score of {fraud_score:.2%} (Decision Threshold: {optimal_threshold:.2f}). "
            f"Primary risk driver is {primary_reason}, indicating potential money laundering or mule account structuring."
        )
    else:
        return (
            f"APPROVED: Transaction classified as legitimate (risk score: {fraud_score:.2%}). "
            f"Account activity exhibits normal behavioral patterns."
        )


@app.get("/health")
def health_check() -> Dict[str, str]:
    """health check endpoint for container probes."""
    return {"status": "ok", "service": "aml-fraud-detection-api"}


@app.post("/predict", response_model=PredictionResponse)
def predict_fraud(payload: TransactionPayload) -> PredictionResponse:
    """score a transaction for laundering risk and generate shap feature contributions."""
    global model, explainer, optimal_threshold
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
        else:
            row_data[col] = 0.0

    input_df = pd.DataFrame([row_data], columns=expected_cols)

    fraud_score = float(model.predict_proba(input_df)[0, 1])

    shap_vals = explainer.shap_values(input_df)
    if isinstance(shap_vals, list):
        shap_array = shap_vals[1][0]
    else:
        shap_array = shap_vals[0]

    shap_dict = {
        col: round(float(val), 4) for col, val in zip(expected_cols, shap_array)
    }

    is_flagged = bool(fraud_score >= optimal_threshold)
    status = "ALERT" if is_flagged else "APPROVED"

    narrative = generate_narrative_explanation(fraud_score, is_flagged, shap_dict, payload)

    return PredictionResponse(
        fraud_score=round(fraud_score, 4),
        is_flagged=is_flagged,
        status=status,
        decision_threshold=round(optimal_threshold, 2),
        shap_explanations=shap_dict,
        narrative_explanation=narrative,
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
            cwd=str(PROJECT_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=300,
        )
        duration = round(time.time() - start_time, 2)

        # reload model if training script completed successfully
        if script_name in ["04_train_models.py", "run_pipeline.py"] and proc.returncode == 0:
            load_ml_model()

        return {
            "script_name": script_name,
            "returncode": proc.returncode,
            "status": "SUCCESS" if proc.returncode == 0 else "ERROR",
            "stdout": proc.stdout,
            "stderr": proc.stderr,
            "duration_seconds": duration,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
    except subprocess.TimeoutExpired:
        return {
            "script_name": script_name,
            "returncode": -1,
            "status": "TIMEOUT",
            "stdout": "",
            "stderr": "Execution timed out after 300 seconds.",
            "duration_seconds": 300.0,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
    except Exception as e:
        return {
            "script_name": script_name,
            "returncode": -1,
            "status": "FAILED",
            "stdout": "",
            "stderr": str(e),
            "duration_seconds": round(time.time() - start_time, 2),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }


@app.get("/api/metrics/models")
def get_model_evaluation_metrics() -> Dict[str, Any]:
    """read both synthetic and real model evaluation results directly from persistent JSON files."""
    synthetic_data = None
    real_data = None

    if SYNTHETIC_EVAL_PATH.exists():
        try:
            with open(SYNTHETIC_EVAL_PATH, "r", encoding="utf-8") as f:
                synthetic_data = json.load(f)
        except Exception as e:
            synthetic_data = {"error": f"Failed to parse {SYNTHETIC_EVAL_PATH.name}: {str(e)}"}

    if REAL_EVAL_PATH.exists():
        try:
            with open(REAL_EVAL_PATH, "r", encoding="utf-8") as f:
                real_data = json.load(f)
        except Exception as e:
            real_data = {"error": f"Failed to parse {REAL_EVAL_PATH.name}: {str(e)}"}

    return {
        "synthetic": synthetic_data,
        "real": real_data,
        "is_model_loaded": model is not None,
    }


@app.get("/api/metrics/cycles")
def get_detected_cycles_summary() -> Dict[str, Any]:
    """read graph detected cycles summary directly from persistent JSON file."""
    if not CYCLES_SUMMARY_PATH.exists():
        return {"data": None, "status": "NOT_YET_RUN", "message": "Run scripts/05_detect_cycles.py to view cycle metrics."}

    try:
        with open(CYCLES_SUMMARY_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        return {"data": data, "status": "AVAILABLE"}
    except Exception as e:
        return {"data": None, "status": "ERROR", "message": f"Failed to read file: {str(e)}"}


@app.get("/api/gcp/status")
def get_gcp_live_status() -> Dict[str, Any]:
    """query gcloud CLI live for Dataproc jobs, clusters, and GCS storage status with detailed parsed metadata."""
    start_time = time.time()
    
    # 1. query active project
    proj_proc = subprocess.run(
        ["gcloud", "config", "get-value", "project"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    current_project = proj_proc.stdout.strip() if proj_proc.returncode == 0 else "unknown"

    # 2. query dataproc jobs
    jobs_proc = subprocess.run(
        ["gcloud", "dataproc", "jobs", "list", "--region=us-east1", "--format=json"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    jobs_data = []
    jobs_error = None
    parsed_jobs = []
    if jobs_proc.returncode == 0:
        try:
            jobs_data = json.loads(jobs_proc.stdout) if jobs_proc.stdout.strip() else []
            for j in jobs_data:
                job_ref = j.get("reference", {})
                status_obj = j.get("status", {})
                placement = j.get("placement", {})
                pyspark = j.get("pysparkJob", {})
                
                parsed_jobs.append({
                    "job_id": job_ref.get("jobId", "unknown"),
                    "project_id": job_ref.get("projectId", current_project),
                    "state": status_obj.get("state", "UNKNOWN"),
                    "state_start_time": status_obj.get("stateStartTime", "unknown"),
                    "details": status_obj.get("details", ""),
                    "cluster_name": placement.get("clusterName", "unknown"),
                    "main_python_file": pyspark.get("mainPythonFileUri", ""),
                    "python_files": pyspark.get("pythonFileUris", []),
                    "args": pyspark.get("args", []),
                    "driver_output_uri": j.get("driverOutputResourceUri", ""),
                })
        except Exception as e:
            jobs_error = f"JSON parse error on jobs output: {str(e)}"
    else:
        jobs_error = jobs_proc.stderr.strip() or f"gcloud exit code {jobs_proc.returncode}"

    # 3. query dataproc clusters
    clusters_proc = subprocess.run(
        ["gcloud", "dataproc", "clusters", "list", "--region=us-east1", "--format=json"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    clusters_data = []
    clusters_error = None
    if clusters_proc.returncode == 0:
        try:
            clusters_data = json.loads(clusters_proc.stdout) if clusters_proc.stdout.strip() else []
        except Exception as e:
            clusters_error = f"JSON parse error on clusters output: {str(e)}"
    else:
        clusters_error = clusters_proc.stderr.strip() or f"gcloud exit code {clusters_proc.returncode}"

    # 4. query GCS bucket
    bucket_url = f"gs://antifraud-data-{current_project}/processed/"
    storage_proc = subprocess.run(
        ["gcloud", "storage", "ls", bucket_url],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    raw_bucket_url = f"gs://antifraud-data-{current_project}/raw/"
    raw_storage_proc = subprocess.run(
        ["gcloud", "storage", "ls", raw_bucket_url],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "query_duration_seconds": round(time.time() - start_time, 2),
        "gcp_project_id": current_project,
        "region": "us-east1",
        "jobs": {
            "success": jobs_proc.returncode == 0,
            "items": parsed_jobs,
            "raw_items": jobs_data,
            "error": jobs_error,
            "raw_stderr": jobs_proc.stderr.strip(),
        },
        "clusters": {
            "success": clusters_proc.returncode == 0,
            "items": clusters_data,
            "active_count": len(clusters_data),
            "error": clusters_error,
            "raw_stderr": clusters_proc.stderr.strip(),
        },
        "storage": {
            "bucket_queried": bucket_url,
            "processed_exists": storage_proc.returncode == 0,
            "processed_output": storage_proc.stdout.strip(),
            "raw_exists": raw_storage_proc.returncode == 0,
            "raw_output": raw_storage_proc.stdout.strip(),
            "raw_stderr": storage_proc.stderr.strip(),
        },
    }


@app.post("/api/tests/run")
def run_pytest_suite() -> Dict[str, Any]:
    """execute pytest suite live and return raw output."""
    start_time = time.time()
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", "tests/", "-vv"],
            cwd=str(PROJECT_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=120,
        )
        duration = round(time.time() - start_time, 2)
        return {
            "returncode": proc.returncode,
            "status": "PASSED" if proc.returncode == 0 else "FAILED",
            "stdout": proc.stdout,
            "stderr": proc.stderr,
            "duration_seconds": duration,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
    except Exception as e:
        return {
            "returncode": -1,
            "status": "ERROR",
            "stdout": "",
            "stderr": str(e),
            "duration_seconds": round(time.time() - start_time, 2),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }


# Mount static assets if directory exists
STATIC_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")

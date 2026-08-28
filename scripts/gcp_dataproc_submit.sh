#!/bin/bash
# gcp dataproc submit script for aml fraud detection pipeline

set -e

# default gcp parameters
GCP_PROJECT_ID="${GCP_PROJECT_ID:-antifraud-demo-123}"
GCS_BUCKET_NAME="${GCS_BUCKET_NAME:-antifraud-data-${GCP_PROJECT_ID}}"
DATAPROC_CLUSTER_NAME="${DATAPROC_CLUSTER_NAME:-aml-spark-cluster}"
REGION="${REGION:-us-east1}"

echo "=================================================="
echo "GCP DATAPROC SPARK JOB SUBMISSION"
echo "Project:  ${GCP_PROJECT_ID}"
echo "Bucket:   gs://${GCS_BUCKET_NAME}"
echo "Cluster:  ${DATAPROC_CLUSTER_NAME}"
echo "Region:   ${REGION}"
echo "=================================================="

# step 1: enable required gcp apis
echo "[1/6] enabling required gcp apis..."
gcloud services enable storage.googleapis.com dataproc.googleapis.com cloudresourcemanager.googleapis.com compute.googleapis.com --project="${GCP_PROJECT_ID}" || true

# step 2: ensure gcs bucket exists
echo "[2/6] ensuring gcs bucket exists..."
gcloud storage buckets create "gs://${GCS_BUCKET_NAME}" --project="${GCP_PROJECT_ID}" --location="${REGION}" 2>/dev/null || true

# step 3: package src directory for dataproc python path
echo "[3/6] packaging src module for dataproc..."
zip -r /tmp/src.zip src/ > /dev/null

# step 4: upload raw data, zip package, and PySpark script to GCS
echo "[4/6] uploading data and spark package to gcs..."
gcloud storage cp data/raw/ibm_aml_sample.csv "gs://${GCS_BUCKET_NAME}/raw/ibm_aml_sample.csv"
gcloud storage cp /tmp/src.zip "gs://${GCS_BUCKET_NAME}/src.zip"
gcloud storage cp scripts/03_build_features.py "gs://${GCS_BUCKET_NAME}/scripts/03_build_features.py"

# step 5: create single-node dataproc cluster if not already running
echo "[5/6] ensuring dataproc cluster exists in ${REGION}..."
gcloud dataproc clusters create "${DATAPROC_CLUSTER_NAME}" \
    --project="${GCP_PROJECT_ID}" \
    --region="${REGION}" \
    --single-node \
    --master-machine-type=e2-standard-2 \
    --master-boot-disk-size=30GB \
    --image-version=2.1-debian11 2>/dev/null || true

# step 6: submit spark job to dataproc cluster
echo "[6/6] submitting pyspark feature engineering job to dataproc..."
gcloud dataproc jobs submit pyspark "gs://${GCS_BUCKET_NAME}/scripts/03_build_features.py" \
    --cluster="${DATAPROC_CLUSTER_NAME}" \
    --region="${REGION}" \
    --py-files="gs://${GCS_BUCKET_NAME}/src.zip" \
    -- \
    --input_path="gs://${GCS_BUCKET_NAME}/raw/ibm_aml_sample.csv" \
    --output_path="gs://${GCS_BUCKET_NAME}/processed/features.parquet"

# step 7: delete cluster to prevent ongoing billing
echo "deleting dataproc cluster to stop billing..."
gcloud dataproc clusters delete "${DATAPROC_CLUSTER_NAME}" --region="${REGION}" --quiet

echo "=================================================="
echo "GCP DATAPROC JOB COMPLETED AND CLUSTER DELETED CLEANLY!"
echo "=================================================="

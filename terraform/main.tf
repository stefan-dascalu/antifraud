# terraform configuration for gcp infrastructure (gcs bucket & cloud run service)

terraform {
  required_version = ">= 1.5.0"
  required_providers {
    google = {
      source  = "hashicorp/google"
      version = "~> 5.0"
    }
  }
}

provider "google" {
  project = var.gcp_project_id
  region  = var.gcp_region
}

variable "gcp_project_id" {
  type        = string
  description = "gcp project id"
  default     = "my-gcp-project"
}

variable "gcp_region" {
  type        = string
  description = "gcp deployment region"
  default     = "us-central1"
}

# 1. google cloud storage bucket for spark data & parquet store
resource "google_storage_bucket" "antifraud_bucket" {
  name                     = "${var.gcp_project_id}-antifraud-data"
  location                 = var.gcp_region
  force_destroy            = true
  uniform_bucket_level_access = true

  lifecycle_rule {
    condition {
      age = 30
    }
    action {
      type = "Delete"
    }
  }
}

# 2. cloud run service for containerized fastapi prediction api
resource "google_cloud_run_v2_service" "aml_api_service" {
  name     = "aml-fraud-api-service"
  location = var.gcp_region
  ingress  = "INGRESS_TRAFFIC_ALL"

  template {
    containers {
      image = "gcr.io/${var.gcp_project_id}/aml-fraud-api:latest"
      resources {
        limits = {
          cpu    = "1000m"
          memory = "1024Mi"
        }
      }
      ports {
        container_port = 8000
      }
    }
  }
}

output "gcs_bucket_name" {
  value = google_storage_bucket.antifraud_bucket.name
}

output "cloud_run_service_url" {
  value = google_cloud_run_v2_service.aml_api_service.uri
}

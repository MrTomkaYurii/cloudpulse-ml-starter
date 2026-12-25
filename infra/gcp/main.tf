# Той самий сервіс у Google Cloud Run. Перевірено командою validate, без облікового запису
terraform {
  required_version = ">= 1.8"
  required_providers {
    google = { source = "hashicorp/google", version = "~> 7.0" }
  }
  backend "gcs" {} # стан лежить у сховищі, а не на ноутбуці і не в Git
}

variable "project" { type = string }
variable "region" {
  type    = string
  default = "europe-west1" # Бельгія: дешевша зона цін, ніж Варшава
}
variable "image" { type = string }
variable "billing_account" { type = string }

provider "google" {
  project        = var.project
  region         = var.region
  default_labels = { app = "bikepulse", cost-center = "mobility" }
}

resource "google_service_account" "api" {
  account_id = "bikepulse-api"
}

resource "google_secret_manager_secret" "db" {
  secret_id = "database-url"
  replication {
    auto {}
  }
}

resource "google_secret_manager_secret_iam_member" "read_db" {
  secret_id = google_secret_manager_secret.db.id
  role      = "roles/secretmanager.secretAccessor" # лише читати і лише цей секрет
  member    = "serviceAccount:${google_service_account.api.email}"
}

resource "google_cloud_run_v2_service" "api" {
  name     = "bikepulse-api"
  location = var.region
  template {
    service_account                  = google_service_account.api.email
    max_instance_request_concurrency = 40
    scaling {
      min_instance_count = 1 # не засинаємо: перший запит не чекає
      max_instance_count = 5 # більше не заплатимо навіть під час атаки
    }
    containers {
      image = var.image
      ports { container_port = 7860 }
      resources { limits = { cpu = "1", memory = "512Mi" } }
      startup_probe {
        http_get { path = "/ready" }
      }
      env {
        name = "DATABASE_URL"
        value_source {
          secret_key_ref {
            secret  = google_secret_manager_secret.db.secret_id
            version = "latest"
          }
        }
      }
    }
  }
}

resource "google_billing_budget" "month" {
  billing_account = var.billing_account
  display_name    = "BikePulse, 30 USD на місяць"
  amount {
    specified_amount {
      currency_code = "USD"
      units         = "30"
    }
  }
  threshold_rules { threshold_percent = 0.5 }
  threshold_rules { threshold_percent = 0.9 }
}

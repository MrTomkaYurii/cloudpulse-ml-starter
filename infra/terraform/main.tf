terraform {
  required_version = ">= 1.6.0"
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 5.70"
    }
  }
}

provider "aws" {
  region = var.aws_region
}

# 1. Encrypted Data Lake & Model Artifact Bucket (replaces DagsHub S3 DVC remote)
resource "aws_s3_bucket" "ml_artifacts" {
  bucket = "${var.project_name}-${var.environment}-artifacts"
  tags   = local.common_tags
}

resource "aws_s3_bucket_versioning" "ml_artifacts" {
  bucket = aws_s3_bucket.ml_artifacts.id
  versioning_configuration {
    status = "Enabled"
  }
}

resource "aws_s3_bucket_server_side_encryption_configuration" "ml_artifacts" {
  bucket = aws_s3_bucket.ml_artifacts.id
  rule {
    apply_server_side_encryption_by_default {
      sse_algorithm = "AES256"
    }
  }
}

resource "aws_s3_bucket_lifecycle_configuration" "ml_artifacts" {
  bucket = aws_s3_bucket.ml_artifacts.id
  rule {
    id     = "archive-old-parquet-and-quarantine"
    status = "Enabled"
    filter {}
    transition {
      days          = 90
      storage_class = "STANDARD_IA"
    }
    expiration {
      days = 365
    }
  }
}

# 2. Container Registry (replaces GHCR ghcr.io)
resource "aws_ecr_repository" "serving_image" {
  name                 = "${var.project_name}-serving"
  image_tag_mutability = "IMMUTABLE"
  image_scanning_configuration {
    scan_on_push = true
  }
  tags = local.common_tags
}

# 3. Least-Privilege IAM Execution Role for Training & Serving
resource "aws_iam_role" "ml_execution" {
  name = "${var.project_name}-${var.environment}-ml-role"
  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Effect    = "Allow"
        Principal = { Service = ["sagemaker.amazonaws.com", "tasks.apprunner.amazonaws.com"] }
        Action    = "sts:AssumeRole"
      }
    ]
  })
  tags = local.common_tags
}

resource "aws_iam_role_policy" "s3_least_privilege" {
  name = "${var.project_name}-s3-least-privilege"
  role = aws_iam_role.ml_execution.id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Effect   = "Allow"
        Action   = ["s3:GetObject", "s3:PutObject", "s3:ListBucket"]
        Resource = [aws_s3_bucket.ml_artifacts.arn, "${aws_s3_bucket.ml_artifacts.arn}/*"]
      }
    ]
  })
}

# 4. CloudWatch P95 Latency SLA Alarm (replaces Grafana Alert Rule)
resource "aws_cloudwatch_metric_alarm" "serving_p95_sla" {
  alarm_name          = "${var.project_name}-${var.environment}-p95-latency-breach"
  comparison_operator = "GreaterThanThreshold"
  evaluation_periods  = 2
  metric_name         = "ModelLatency"
  namespace           = "AWS/SageMaker"
  period              = 300
  extended_statistic  = "p95"
  threshold           = var.latency_sla_ms * 1000
  alarm_description   = "Triggers when online inference P95 latency exceeds SLA."
  tags                = local.common_tags
}

locals {
  common_tags = {
    Project     = var.project_name
    Environment = var.environment
    ManagedBy   = "Terraform"
  }
}

# TODO 1 (Lab10): Додайте aws_cloudwatch_metric_alarm із порогом var.p95_latency_alarm_ms

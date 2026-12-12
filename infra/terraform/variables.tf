variable "aws_region" {
  description = "Target AWS region for CloudPulse deployment"
  type        = string
  default     = "eu-central-1"
}

variable "project_name" {
  description = "Project prefix for cloud resource naming"
  type        = string
  default     = "cloudpulse"
}

variable "environment" {
  description = "Deployment environment (dev, staging, prod)"
  type        = string
  default     = "prod"
}

variable "latency_sla_ms" {
  description = "Online serving P95 latency SLA threshold in milliseconds"
  type        = number
  default     = 15
}

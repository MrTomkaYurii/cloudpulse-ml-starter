output "artifact_bucket_name" {
  description = "S3 bucket storing DVC data, MLflow artifacts, and ONNX models"
  value       = aws_s3_bucket.ml_artifacts.bucket
}

output "ecr_repository_url" {
  description = "ECR URI for immutable CloudPulse serving Docker images"
  value       = aws_ecr_repository.serving_image.repository_url
}

output "ml_execution_role_arn" {
  description = "Least-privilege IAM role ARN for SageMaker / App Runner"
  value       = aws_iam_role.ml_execution.arn
}

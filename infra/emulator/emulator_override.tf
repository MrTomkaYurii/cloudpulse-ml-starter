# Навчальний режим: замість справжнього AWS команди йдуть до емулятора moto на вашому комп'ютері.
# Скопіюйте файл у infra/terraform/. Terraform сам накладає файли *_override.tf поверх main.tf.
# Перед роботою зі справжнім AWS цей файл треба прибрати.
provider "aws" {
  region                      = var.aws_region
  access_key                  = "test"
  secret_key                  = "test"
  s3_use_path_style           = true
  skip_credentials_validation = true
  skip_metadata_api_check     = true
  skip_requesting_account_id  = true

  endpoints {
    s3         = "http://localhost:5000"
    ecr        = "http://localhost:5000"
    iam        = "http://localhost:5000"
    sts        = "http://localhost:5000"
    cloudwatch = "http://localhost:5000"
  }
}

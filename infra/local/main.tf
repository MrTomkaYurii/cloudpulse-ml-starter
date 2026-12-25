# Сервіс BikePulse на своєму комп'ютері: та сама мова, що й для хмари, тільки безкоштовно
terraform {
  required_version = ">= 1.8"
  required_providers {
    docker = { source = "kreuzwerker/docker", version = "~> 3.0" }
  }
}

variable "image" {
  type        = string
  description = "Образ із номером коміту, а не latest"
  default     = "bikepulse-api:0.5"
}

variable "replicas" {
  type    = number
  default = 2
  validation {
    condition     = var.replicas >= 2 && var.replicas <= 6
    error_message = "Від двох копій (одна може впасти) до шести (межа бюджету)."
  }
}

variable "database_url" {
  type      = string
  sensitive = true
}

resource "docker_network" "city" {
  name = "bp-tf-net"
}

resource "docker_container" "api" {
  count       = var.replicas
  name        = "bp-tf-api-${count.index + 1}"
  image       = var.image
  memory      = 512
  memory_swap = 1024 # Docker ставить сам; без цього рядка план ніколи не буде порожнім
  restart     = "unless-stopped"
  env         = ["DATABASE_URL=${var.database_url}", "ROUTING_MODE=single"]
  networks_advanced { name = docker_network.city.name }
  labels {
    label = "cost-center"
    value = "bikepulse"
  }
}

output "containers" {
  value = docker_container.api[*].name
}

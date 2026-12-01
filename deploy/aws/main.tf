# The inference service on AWS Lambda: a container image in ECR (the Dockerfile's `lambda`
# target, FastAPI behind the AWS Lambda Web Adapter), the ONNX model in S3 (downloaded to
# /tmp at cold start), and a function URL that only IAM-signed requests can call.
# Sized for the free tier: 2 GB memory, 30 s timeout, reserved concurrency left unset,
# one-day log retention. Every resource carries project = vision-train-to-serve.
#
# Two applies (scripts/aws_run.sh): first with create_function = false to make the ECR
# repository and upload the model, then push the image, then create_function = true.

terraform {
  required_version = ">= 1.6"
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 5.80"
    }
  }
}

variable "region" {
  type    = string
  default = "us-east-1"
}

variable "run_id" {
  description = "suffix that keeps names unique per run"
  type        = string
}

variable "model_path" {
  description = "local ONNX file uploaded to S3"
  type        = string
  default     = "../../artifacts/model.onnx"
}

variable "create_function" {
  type    = bool
  default = false
}

variable "image_tag" {
  type    = string
  default = "lambda"
}

variable "memory_mb" {
  type    = number
  default = 2048
}

provider "aws" {
  region = var.region
  default_tags {
    tags = {
      project = "vision-train-to-serve"
      run     = var.run_id
    }
  }
}

locals {
  name = "vtts-${var.run_id}"
}

data "aws_caller_identity" "me" {}

resource "aws_ecr_repository" "service" {
  name                 = "vision-train-to-serve"
  image_tag_mutability = "MUTABLE"
  force_delete         = true
}

resource "aws_s3_bucket" "models" {
  bucket        = "${local.name}-models-${data.aws_caller_identity.me.account_id}"
  force_destroy = true
}

resource "aws_s3_bucket_public_access_block" "models" {
  bucket                  = aws_s3_bucket.models.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

resource "aws_s3_object" "model" {
  bucket = aws_s3_bucket.models.id
  key    = "model.onnx"
  source = var.model_path
  etag   = filemd5(var.model_path)
}

data "aws_iam_policy_document" "assume" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["lambda.amazonaws.com"]
    }
  }
}

resource "aws_iam_role" "function" {
  name               = "${local.name}-function"
  assume_role_policy = data.aws_iam_policy_document.assume.json
}

data "aws_iam_policy_document" "function" {
  statement {
    actions   = ["s3:GetObject"]
    resources = ["${aws_s3_bucket.models.arn}/${aws_s3_object.model.key}"]
  }
  statement {
    actions   = ["logs:CreateLogStream", "logs:PutLogEvents"]
    resources = ["${aws_cloudwatch_log_group.function.arn}:*"]
  }
}

resource "aws_iam_role_policy" "function" {
  name   = "${local.name}-function"
  role   = aws_iam_role.function.id
  policy = data.aws_iam_policy_document.function.json
}

resource "aws_cloudwatch_log_group" "function" {
  name              = "/aws/lambda/${local.name}"
  retention_in_days = 1
}

resource "aws_lambda_function" "service" {
  count         = var.create_function ? 1 : 0
  function_name = local.name
  role          = aws_iam_role.function.arn
  package_type  = "Image"
  image_uri     = "${aws_ecr_repository.service.repository_url}:${var.image_tag}"
  architectures = ["x86_64"]
  memory_size   = var.memory_mb
  timeout       = 30
  environment {
    variables = {
      MODEL_S3_URI = "s3://${aws_s3_bucket.models.id}/${aws_s3_object.model.key}"
      ORT_THREADS  = "2"
    }
  }
  depends_on = [aws_iam_role_policy.function, aws_cloudwatch_log_group.function]
}

resource "aws_lambda_function_url" "service" {
  count              = var.create_function ? 1 : 0
  function_name      = aws_lambda_function.service[0].function_name
  authorization_type = "AWS_IAM"
}

output "ecr_repository_url" {
  value = aws_ecr_repository.service.repository_url
}

output "function_name" {
  value = var.create_function ? aws_lambda_function.service[0].function_name : ""
}

output "function_url" {
  value = var.create_function ? aws_lambda_function_url.service[0].function_url : ""
}

output "model_s3_uri" {
  value = "s3://${aws_s3_bucket.models.id}/${aws_s3_object.model.key}"
}

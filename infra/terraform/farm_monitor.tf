variable "farm_monitor_enabled" {
  type        = bool
  default     = false
  description = "Provision PostgreSQL and a private EC2 worker for satellite field monitoring."
}

variable "farm_monitor_db_subnet_ids" {
  type        = list(string)
  default     = []
  description = "Private RDS subnet IDs in at least two availability zones in the existing VPC."
}

variable "farm_monitor_db_instance_class" {
  type    = string
  default = "db.t4g.medium"
}

variable "farm_monitor_worker_instance_type" {
  type    = string
  default = "t3.medium"
}

variable "farm_monitor_worker_config_parameter" {
  type        = string
  default     = "/agriculture-rag/production/farm-worker-env"
  description = "SSM SecureString for the worker environment file."
}

resource "aws_security_group" "farm_monitor_db" {
  count       = var.farm_monitor_enabled ? 1 : 0
  name        = "agriculture-farm-monitor-db"
  description = "Private farm monitor database"
  vpc_id      = var.vpc_id
}

resource "aws_security_group" "farm_monitor_worker" {
  count       = var.farm_monitor_enabled ? 1 : 0
  name        = "agriculture-farm-monitor-worker"
  description = "Outbound satellite access and managed deployment for the raster worker"
  vpc_id      = var.vpc_id

  egress {
    description = "HTTPS to Earth Search, public Sentinel-2 assets, ECR, and SSM"
    protocol    = "tcp"
    from_port   = 443
    to_port     = 443
    cidr_blocks = ["0.0.0.0/0"]
  }

  egress {
    description     = "PostgreSQL"
    protocol        = "tcp"
    from_port       = 5432
    to_port         = 5432
    security_groups = [aws_security_group.farm_monitor_db[0].id]
  }
}

resource "aws_vpc_security_group_ingress_rule" "farm_monitor_db_api" {
  count                        = var.farm_monitor_enabled ? 1 : 0
  security_group_id            = aws_security_group.farm_monitor_db[0].id
  referenced_security_group_id = aws_security_group.api.id
  ip_protocol                  = "tcp"
  from_port                    = 5432
  to_port                      = 5432
}

resource "aws_vpc_security_group_ingress_rule" "farm_monitor_db_worker" {
  count                        = var.farm_monitor_enabled ? 1 : 0
  security_group_id            = aws_security_group.farm_monitor_db[0].id
  referenced_security_group_id = aws_security_group.farm_monitor_worker[0].id
  ip_protocol                  = "tcp"
  from_port                    = 5432
  to_port                      = 5432
}

resource "aws_db_subnet_group" "farm_monitor" {
  count      = var.farm_monitor_enabled ? 1 : 0
  name       = "agriculture-farm-monitor"
  subnet_ids = var.farm_monitor_db_subnet_ids

  lifecycle {
    precondition {
      condition     = length(toset(var.farm_monitor_db_subnet_ids)) >= 2
      error_message = "Satellite monitoring requires at least two private RDS subnets in distinct availability zones."
    }
  }
}

resource "aws_db_instance" "farm_monitor" {
  count                           = var.farm_monitor_enabled ? 1 : 0
  identifier                      = "agriculture-farm-monitor"
  engine                          = "postgres"
  engine_version                  = "16"
  instance_class                  = var.farm_monitor_db_instance_class
  db_name                         = "farm_monitor"
  username                        = "monitor_admin"
  manage_master_user_password     = true
  storage_type                    = "gp3"
  storage_encrypted               = true
  allocated_storage               = 30
  max_allocated_storage           = 200
  publicly_accessible             = false
  multi_az                        = true
  db_subnet_group_name            = aws_db_subnet_group.farm_monitor[0].name
  vpc_security_group_ids          = [aws_security_group.farm_monitor_db[0].id]
  backup_retention_period         = 14
  copy_tags_to_snapshot           = true
  deletion_protection             = true
  skip_final_snapshot             = false
  final_snapshot_identifier       = "agriculture-farm-monitor-final"
  auto_minor_version_upgrade      = true
  enabled_cloudwatch_logs_exports = ["postgresql"]
}

resource "aws_iam_role" "farm_monitor_worker" {
  count = var.farm_monitor_enabled ? 1 : 0
  name  = "agriculture-farm-monitor-worker"
  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Principal = { Service = "ec2.amazonaws.com" }
      Action    = "sts:AssumeRole"
    }]
  })
}

resource "aws_iam_role_policy_attachment" "farm_monitor_worker_ssm" {
  count      = var.farm_monitor_enabled ? 1 : 0
  role       = aws_iam_role.farm_monitor_worker[0].name
  policy_arn = "arn:aws:iam::aws:policy/AmazonSSMManagedInstanceCore"
}

resource "aws_iam_role_policy" "farm_monitor_worker" {
  count = var.farm_monitor_enabled ? 1 : 0
  role  = aws_iam_role.farm_monitor_worker[0].name
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect   = "Allow"
      Action   = ["ssm:GetParameter"]
      Resource = "arn:aws:ssm:${var.aws_region}:${data.aws_caller_identity.current.account_id}:parameter${var.farm_monitor_worker_config_parameter}"
      }, {
      Effect   = "Allow"
      Action   = ["ecr:GetAuthorizationToken"]
      Resource = "*"
      }, {
      Effect   = "Allow"
      Action   = ["ecr:BatchCheckLayerAvailability", "ecr:GetDownloadUrlForLayer", "ecr:BatchGetImage"]
      Resource = aws_ecr_repository.api.arn
    }]
  })
}

resource "aws_iam_instance_profile" "farm_monitor_worker" {
  count = var.farm_monitor_enabled ? 1 : 0
  name  = "agriculture-farm-monitor-worker"
  role  = aws_iam_role.farm_monitor_worker[0].name
}

resource "aws_instance" "farm_monitor_worker" {
  count                       = var.farm_monitor_enabled ? 1 : 0
  ami                         = var.ami_id
  instance_type               = var.farm_monitor_worker_instance_type
  subnet_id                   = var.subnet_id
  vpc_security_group_ids      = [aws_security_group.farm_monitor_worker[0].id]
  iam_instance_profile        = aws_iam_instance_profile.farm_monitor_worker[0].name
  associate_public_ip_address = false
  user_data                   = file("${path.module}/user_data.sh")

  metadata_options {
    http_tokens = "required"
  }

  root_block_device {
    encrypted   = true
    volume_type = "gp3"
    volume_size = 20
  }

  tags = {
    Name = "agriculture-farm-monitor-worker"
  }
}

resource "aws_cloudwatch_metric_alarm" "farm_monitor_db_storage" {
  count               = var.farm_monitor_enabled ? 1 : 0
  alarm_name          = "agriculture-farm-monitor-db-low-storage"
  comparison_operator = "LessThanThreshold"
  evaluation_periods  = 3
  metric_name         = "FreeStorageSpace"
  namespace           = "AWS/RDS"
  period              = 300
  statistic           = "Minimum"
  threshold           = 5368709120
  alarm_description   = "Less than 5 GiB available in the field-monitoring data store."
  dimensions = {
    DBInstanceIdentifier = aws_db_instance.farm_monitor[0].identifier
  }
}

output "farm_monitor_db_endpoint" {
  value = try(aws_db_instance.farm_monitor[0].endpoint, null)
}

output "farm_monitor_admin_secret_arn" {
  value = try(aws_db_instance.farm_monitor[0].master_user_secret[0].secret_arn, null)
}

output "farm_monitor_worker_instance_id" {
  value = try(aws_instance.farm_monitor_worker[0].id, null)
}

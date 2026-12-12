"""CDK stacks for task 1.3: storage, compute access and cost guardrails.

Orchestration (Step Functions, alarms, budget stop actions) is task 8.
Cost policy: SSE-S3 encryption (no KMS key fee), no NAT/VPC, no endpoints.
"""
from __future__ import annotations

from aws_cdk import CfnOutput, Duration, RemovalPolicy, Stack
from aws_cdk import aws_budgets as budgets
from aws_cdk import aws_ecr as ecr
from aws_cdk import aws_iam as iam
from aws_cdk import aws_s3 as s3
from constructs import Construct

BUDGET_ALERTS_USD = (50, 150, 300)
PROJECT_TAG_KEY = "project"
PROJECT_TAG_VALUE = "odm"


class StorageStack(Stack):
    def __init__(self, scope: Construct, cid: str, **kw) -> None:
        super().__init__(scope, cid, **kw)
        self.bucket = s3.Bucket(
            self,
            "Data",
            block_public_access=s3.BlockPublicAccess.BLOCK_ALL,
            encryption=s3.BucketEncryption.S3_MANAGED,
            enforce_ssl=True,
            versioned=True,
            object_ownership=s3.ObjectOwnership.BUCKET_OWNER_ENFORCED,
            removal_policy=RemovalPolicy.RETAIN,
            lifecycle_rules=[
                s3.LifecycleRule(abort_incomplete_multipart_upload_after=Duration.days(7)),
                s3.LifecycleRule(noncurrent_version_expiration=Duration.days(30)),
            ],
        )
        CfnOutput(self, "BucketName", value=self.bucket.bucket_name)


class ComputeStack(Stack):
    def __init__(self, scope: Construct, cid: str, *, bucket: s3.IBucket, **kw) -> None:
        super().__init__(scope, cid, **kw)
        self.repo = ecr.Repository(
            self,
            "TrainingImages",
            image_scan_on_push=True,
            removal_policy=RemovalPolicy.RETAIN,
            lifecycle_rules=[ecr.LifecycleRule(max_image_count=10)],
        )

        # Least privilege: no managed SageMakerFullAccess policy.
        self.role = iam.Role(
            self,
            "SageMakerExecution",
            assumed_by=iam.ServicePrincipal("sagemaker.amazonaws.com"),
            description="ODM SageMaker Processing/Training jobs",
        )
        bucket.grant_read_write(self.role)
        self.repo.grant_pull(self.role)
        self.role.add_to_policy(
            iam.PolicyStatement(
                actions=["logs:CreateLogGroup", "logs:CreateLogStream", "logs:PutLogEvents",
                         "logs:DescribeLogStreams"],
                resources=[f"arn:aws:logs:{self.region}:{self.account}:log-group:/aws/sagemaker/*"],
            )
        )
        self.role.add_to_policy(
            iam.PolicyStatement(
                actions=["cloudwatch:PutMetricData"],
                resources=["*"],  # PutMetricData does not support resource scoping
                conditions={"StringLike": {"cloudwatch:namespace": ["/aws/sagemaker/*", "ODM/*"]}},
            )
        )
        CfnOutput(self, "RepositoryUri", value=self.repo.repository_uri)
        CfnOutput(self, "SageMakerRoleArn", value=self.role.role_arn)

        # Service role for Bedrock batch inference (LLM baselines, task 6.3).
        # Only this account's Bedrock may assume it; S3 access limited to bedrock/.
        self.bedrock_batch_role = iam.Role(
            self,
            "BedrockBatch",
            assumed_by=iam.ServicePrincipal(
                "bedrock.amazonaws.com",
                conditions={"StringEquals": {"aws:SourceAccount": self.account}},
            ),
            description="ODM Bedrock batch inference jobs",
        )
        bucket.grant_read_write(self.bedrock_batch_role, "bedrock/*")
        self.bedrock_batch_role.add_to_policy(
            iam.PolicyStatement(
                actions=["s3:ListBucket"],
                resources=[bucket.bucket_arn],
                conditions={"StringLike": {"s3:prefix": ["bedrock/*"]}},
            )
        )
        self.bedrock_batch_role.add_to_policy(
            iam.PolicyStatement(
                actions=["bedrock:InvokeModel"],
                resources=[
                    "arn:aws:bedrock:*::foundation-model/anthropic.claude-sonnet-5-5*",
                    f"arn:aws:bedrock:{self.region}:{self.account}:inference-profile/us.anthropic.claude-sonnet-5-5*",
                    "arn:aws:bedrock:*::foundation-model/qwen.qwen3-32b*",
                ],
            )
        )
        CfnOutput(self, "BedrockBatchRoleArn", value=self.bedrock_batch_role.role_arn)


class CostStack(Stack):
    def __init__(self, scope: Construct, cid: str, *, alert_email: str, **kw) -> None:
        super().__init__(scope, cid, **kw)
        if "@" not in alert_email:
            raise ValueError("alert_email context value must be an email address")
        subscribers = [budgets.CfnBudget.SubscriberProperty(
            subscription_type="EMAIL", address=alert_email)]
        notifications = [
            budgets.CfnBudget.NotificationWithSubscribersProperty(
                notification=budgets.CfnBudget.NotificationProperty(
                    notification_type="ACTUAL",
                    comparison_operator="GREATER_THAN",
                    threshold=amount,
                    threshold_type="ABSOLUTE_VALUE",
                ),
                subscribers=subscribers,
            )
            for amount in BUDGET_ALERTS_USD
        ]
        notifications.append(
            budgets.CfnBudget.NotificationWithSubscribersProperty(
                notification=budgets.CfnBudget.NotificationProperty(
                    notification_type="FORECASTED",
                    comparison_operator="GREATER_THAN",
                    threshold=100,
                    threshold_type="PERCENTAGE",
                ),
                subscribers=subscribers,
            )
        )
        budgets.CfnBudget(
            self,
            "MonthlyCap",
            budget=budgets.CfnBudget.BudgetDataProperty(
                budget_name="odm-monthly",
                budget_type="COST",
                time_unit="MONTHLY",
                budget_limit=budgets.CfnBudget.SpendProperty(
                    amount=max(BUDGET_ALERTS_USD), unit="USD"),
                # Project-only spend: requires the "project" cost allocation tag
                # to be activated in Billing. Untagged spend is not counted.
                cost_filters={"TagKeyValue": [f"user:{PROJECT_TAG_KEY}${PROJECT_TAG_VALUE}"]},
            ),
            notifications_with_subscribers=notifications,
        )

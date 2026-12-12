import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("aws_cdk")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "infra"))

import aws_cdk as cdk  # noqa: E402
from aws_cdk.assertions import Match, Template  # noqa: E402

from odm_infra.stacks import ComputeStack, CostStack, StorageStack  # noqa: E402


@pytest.fixture(scope="module")
def templates():
    app = cdk.App()
    env = cdk.Environment(account="123456789012", region="us-east-1")
    st = StorageStack(app, "S", env=env)
    co = ComputeStack(app, "C", bucket=st.bucket, env=env)
    cs = CostStack(app, "B", alert_email="a@example.com", env=env)
    return Template.from_stack(st), Template.from_stack(co), Template.from_stack(cs)


def test_bucket_private_and_encrypted(templates):
    t = templates[0]
    t.has_resource_properties("AWS::S3::Bucket", {
        "PublicAccessBlockConfiguration": {
            "BlockPublicAcls": True, "BlockPublicPolicy": True,
            "IgnorePublicAcls": True, "RestrictPublicBuckets": True},
        "BucketEncryption": {"ServerSideEncryptionConfiguration": [
            {"ServerSideEncryptionByDefault": {"SSEAlgorithm": "AES256"}}]},
    })
    t.has_resource("AWS::S3::Bucket", {"DeletionPolicy": "Retain"})
    # enforce_ssl adds a deny on aws:SecureTransport=false
    t.has_resource_properties("AWS::S3::BucketPolicy", {"PolicyDocument": {"Statement": Match.array_with([
        Match.object_like({"Effect": "Deny", "Condition": {"Bool": {"aws:SecureTransport": "false"}}})])}})


def test_role_has_no_broad_managed_policy(templates):
    t = templates[1]
    for role in t.find_resources("AWS::IAM::Role").values():
        assert "ManagedPolicyArns" not in role["Properties"]
    t.resource_count_is("AWS::ECR::Repository", 1)


def test_bedrock_batch_role_is_account_scoped(templates):
    t = templates[1]
    t.has_resource_properties("AWS::IAM::Role", {"AssumeRolePolicyDocument": {"Statement": Match.array_with([
        Match.object_like({"Principal": {"Service": "bedrock.amazonaws.com"},
                           "Condition": {"StringEquals": {"aws:SourceAccount": "123456789012"}}})])}})
    policies = json.dumps(t.find_resources("AWS::IAM::Policy"))
    assert "bedrock:InvokeModel" in policies and "bedrock/*" in policies


def test_budget_thresholds(templates):
    t = templates[2]
    budget = next(iter(t.find_resources("AWS::Budgets::Budget").values()))["Properties"]
    actual = sorted(n["Notification"]["Threshold"] for n in budget["NotificationsWithSubscribers"]
                    if n["Notification"]["NotificationType"] == "ACTUAL")
    assert actual == [50, 150, 300]
    assert budget["Budget"]["BudgetLimit"] == {"Amount": 300, "Unit": "USD"}
    assert budget["Budget"]["CostFilters"] == {"TagKeyValue": ["user:project$odm"]}
    emails = {s["Address"] for n in budget["NotificationsWithSubscribers"] for s in n["Subscribers"]}
    assert emails == {"a@example.com"}


def test_cost_stack_rejects_bad_email():
    with pytest.raises(ValueError):
        CostStack(cdk.App(), "X", alert_email="")

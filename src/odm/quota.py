"""SageMaker quota check (task 1.4, R9.3). Read-only: lists quotas, changes nothing.

Usage: python -m odm.quota --recipe recipes/odm-v1.yaml [--region us-east-1] [--out quota_report.json]
"""
from __future__ import annotations

import argparse
import json
import sys

import yaml


def required_quotas(compute: dict) -> list[dict]:
    """Quota names (as listed by Service Quotas) and the minimum instance count needed."""
    train = compute.get("train_instance", "ml.g5.2xlarge")
    cpu = compute.get("eval_cpu_instance", "ml.c6i.4xlarge")
    spot = compute.get("use_spot", True)
    needs = [
        {"name": f"{train} for {'spot ' if spot else ''}training job usage", "min": 1,
         "why": "LoRA training (task 7)"},
        {"name": f"{train} for processing job usage", "min": 1,
         "why": "GPU baselines, evaluation, serving runs (tasks 6.2, 9)"},
        {"name": f"{cpu} for processing job usage", "min": 1,
         "why": "CPU serving runs (task 9.3)"},
    ]
    return needs


def evaluate(needs: list[dict], available: dict) -> list[dict]:
    """available: quota name -> {"value": float, "code": str}."""
    report = []
    for need in needs:
        found = available.get(need["name"])
        if found is None:
            status, value, code = "NOT_FOUND", None, None
        else:
            value, code = found["value"], found["code"]
            status = "OK" if value >= need["min"] else "REQUEST_INCREASE"
        report.append({**need, "status": status, "current": value, "quota_code": code})
    return report


def fetch_sagemaker_quotas(region: str) -> dict:
    import boto3

    client = boto3.client("service-quotas", region_name=region)
    out = {}
    for page in client.get_paginator("list_service_quotas").paginate(ServiceCode="sagemaker"):
        for q in page["Quotas"]:
            out[q["QuotaName"]] = {"value": q["Value"], "code": q["QuotaCode"]}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--recipe", required=True)
    ap.add_argument("--region", default="us-east-1")
    ap.add_argument("--out", default="quota_report.json")
    args = ap.parse_args(argv)

    with open(args.recipe, encoding="utf-8") as f:
        compute = (yaml.safe_load(f) or {}).get("compute", {})
    report = evaluate(required_quotas(compute), fetch_sagemaker_quotas(args.region))
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"region": args.region, "checks": report}, f, indent=2)

    for r in report:
        line = f"[{r['status']}] {r['name']}: current={r['current']} need>={r['min']} ({r['why']})"
        if r["status"] == "REQUEST_INCREASE":
            line += (f"\n    request: aws service-quotas request-service-quota-increase "
                     f"--service-code sagemaker --quota-code {r['quota_code']} "
                     f"--desired-value {r['min']} --region {args.region}")
        print(line)
    return 0 if all(r["status"] == "OK" for r in report) else 2


if __name__ == "__main__":
    sys.exit(main())

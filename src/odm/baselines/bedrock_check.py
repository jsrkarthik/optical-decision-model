"""Read-only check of the chosen Bedrock baseline models (before task 6.3).

Usage:  python -m odm.baselines.bedrock_check --region us-east-1 --out results/bedrock_models.json

Finds each wanted model by name, records its model ID, the inference types it
supports, and whether this account can invoke it yet. Makes no model calls and
costs nothing. Writes no ARNs or account identifiers.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

WANTED = {
    "large": r"claude.*sonnet.*5[.\-]5",
    "mid": r"qwen3[^a-z]*32b",
    "extra_large_same_family": r"qwen3[^a-z]*235b",
}


def main(argv=None):
    import boto3

    ap = argparse.ArgumentParser()
    ap.add_argument("--region", default="us-east-1")
    ap.add_argument("--out", default="results/bedrock_models.json")
    a = ap.parse_args(argv)
    br = boto3.client("bedrock", region_name=a.region)
    models = br.list_foundation_models()["modelSummaries"]
    report = {"region": a.region, "models": {}}
    for role, pat in WANTED.items():
        rx = re.compile(pat, re.I)
        hits = [m for m in models if rx.search(m.get("modelId", "")) or rx.search(m.get("modelName", ""))]
        entries = []
        for m in hits:
            e = {"modelId": m["modelId"], "modelName": m.get("modelName"),
                 "provider": m.get("providerName"),
                 "inferenceTypes": m.get("inferenceTypesSupported", []),
                 "lifecycle": (m.get("modelLifecycle") or {}).get("status")}
            try:
                av = br.get_foundation_model_availability(modelId=m["modelId"])
                e["availability"] = {k: (v.get("status") if isinstance(v, dict) else v)
                                     for k, v in av.items() if k != "ResponseMetadata" and k != "modelId"}
            except Exception as ex:  # older API versions or no permission
                e["availability_error"] = type(ex).__name__
            entries.append(e)
        report["models"][role] = entries or "NOT FOUND in this region"
    # Cross-region inference profiles (system-defined) that wrap the wanted models.
    try:
        profiles = br.list_inference_profiles(typeEquals="SYSTEM_DEFINED")["inferenceProfileSummaries"]
        report["inference_profiles"] = sorted(
            p["inferenceProfileId"] for p in profiles
            if any(re.search(pat, p["inferenceProfileId"], re.I) for pat in WANTED.values()))
    except Exception as ex:
        report["inference_profiles_error"] = type(ex).__name__
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()

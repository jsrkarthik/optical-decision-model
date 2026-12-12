"""LLM few-shot baselines on Amazon Bedrock (task 6.3, R4.1, R4.3, R6.5, R7.1).

Usage:  python -m odm.baselines.llm all      (resumable; rerun to continue)
        python -m odm.baselines.llm prepare  (build prompts and cost estimate only)
        python -m odm.baselines.llm evaluate (score whatever outputs exist)

Fairness: task description, 4+4 few-shot examples drawn only from the sample's
own training split (per fold for Task A), answer-only format. Models reply with
the option letter and a stated confidence (50-100), which gives the probability
needed for ECE and AUROC; unparseable replies count as wrong at ~zero confidence.

Exact prompts and raw replies are kept under data/llm_runs/ (they contain
benchmark text, which is not redistributed); only metrics go to results/.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import yaml

from odm import metrics as M
from odm.render import Sample, render_prompt

CONFIG = Path("recipes/llm_baselines.yaml")
RUN_DIR = Path("data/llm_runs")
RESULTS = Path("results/baselines/llm.json")
T4 = Path("data/benchmarks/t4_yang")
T1 = Path("data/benchmarks/t1_softfail")
SEED = 11

SYSTEM = ("You are an expert in optical network operations. You answer decision questions "
          "about network state in exactly the requested format.")
TASK_TEXT = {
    "T4_yang_validity": (
        "Task: decide whether a proposed change leaves a network device configuration valid "
        "according to its YANG data model. Each case gives the configuration (RFC 7951 JSON), "
        "the proposed change, and the relevant part of the YANG schema. "
        "Option A means valid, option B means invalid."),
    "T1_soft_failure": (
        "Task: decide whether a soft failure (laser, amplifier, or nonlinear-interference "
        "degradation) is present on an optical lightpath, from summary statistics of its "
        "telemetry over a time window. Option A means no failure, option B means failure."),
}
FORMAT = ("Reply with only the letter of your answer, a space, and your confidence from 50 to 100 "
          "that the answer is correct. Example reply: B 80")
LETTERS = ("A", "B")


# ---- data and prompts --------------------------------------------------------

def load(path: Path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [Sample.from_json(l) for l in f if l.strip()]


def units():
    """(task, unit, train, [(split, samples)]) for every evaluation unit."""
    out = []
    for d in sorted(T4.glob("fold_*")):
        out.append(("T4_yang_validity", d.name, load(d / "train.jsonl"),
                    [("test", load(d / "test.jsonl")), ("robustness_test", load(d / "robustness_test.jsonl"))]))
    out.append(("T1_soft_failure", "single", load(T1 / "train.jsonl"), [("test", load(T1 / "test.jsonl"))]))
    return out


def _h(*parts) -> str:
    return hashlib.sha256(":".join(map(str, parts)).encode()).hexdigest()


def few_shot(train, k, task, unit, seed=SEED):
    """k examples per class, deterministic; failures spread over failure types (Task B)."""
    order = sorted(train, key=lambda s: _h(seed, task, unit, s.id))
    pick = [s for s in order if s.answer_idx == 0][:k]
    pos = [s for s in order if s.answer_idx == 1]
    if task == "T1_soft_failure":
        by_type = {}
        for s in pos:
            by_type.setdefault(s.meta.get("failure_type"), []).append(s)
        types, chosen, i = sorted(by_type), [], 0
        while len(chosen) < k and any(by_type.values()):
            lst = by_type[types[i % len(types)]]
            if lst:
                chosen.append(lst.pop(0))
            i += 1
        pick += chosen
    else:
        pick += pos[:k]
    if sum(s.answer_idx for s in pick) != k or len(pick) != 2 * k:
        raise ValueError(f"not enough training examples per class for {task}/{unit}")
    return sorted(pick, key=lambda s: _h(seed, "order", s.id))  # mixed order, no recency pattern


def build_prefix(task, examples) -> str:
    """Shared part of every prompt in a unit: task, format, solved examples."""
    parts = [TASK_TEXT[task], FORMAT, "", "Solved examples:"]
    for i, ex in enumerate(examples, 1):
        parts += ["", f"Example {i}:", render_prompt(ex) + " " + LETTERS[ex.answer_idx]]
    parts += ["", "Now decide this case:"]
    return "\n".join(parts)


def build_prompt(task, examples, target) -> str:
    """Full prompt = shared prefix + newline + the case. Identical text whether or
    not the prefix is sent as a separately cached block."""
    return build_prefix(task, examples) + "\n" + render_prompt(target)


def prepare(cfg):
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    records, shots, prefixes = [], {}, {}
    for task, unit, train, evals in units():
        ex = few_shot(train, cfg["few_shot_per_class"], task, unit)
        key = f"{task}|{unit}"
        shots[key] = [s.id for s in ex]
        prefixes[key] = build_prefix(task, ex)
        for split, samples in evals:
            for s in samples:
                rid = _h(task, unit, split, s.id)[:24]
                case = render_prompt(s)
                records.append({"rid": rid, "task": task, "unit": unit, "split": split, "sample_id": s.id,
                                "original_id": s.meta.get("original_id"), "y": s.answer_idx,
                                "prefix_key": key, "case": case,
                                "prompt": prefixes[key] + "\n" + case})
    (RUN_DIR / "prefixes.json").write_text(json.dumps(prefixes, ensure_ascii=False), encoding="utf-8")
    with (RUN_DIR / "prompts.jsonl").open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (RUN_DIR / "few_shot_ids.json").write_text(json.dumps(shots, indent=1), encoding="utf-8")
    (RUN_DIR / "system_prompt.txt").write_text(SYSTEM, encoding="utf-8")
    return records


def load_prompts():
    with (RUN_DIR / "prompts.jsonl").open(encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


# ---- cost ------------------------------------------------------------------

CHARS_PER_TOKEN = 3.0  # conservative for JSON-heavy prompts (more tokens = higher estimate)


def estimate(cfg, records) -> dict:
    tokens_in = sum(len(SYSTEM) + len(r["prompt"]) for r in records) / CHARS_PER_TOKEN
    out = {"records": len(records), "est_input_tokens": int(tokens_in), "models": {}}
    total = 0.0
    for name, m in cfg["models"].items():
        tok_out = len(records) * m["max_tokens"]
        std = (tokens_in * m["price_input"] + tok_out * m["price_output"]) / 1e6
        extra = cfg["latency_sample"] + cfg["smoke_samples"]
        std_extra = extra * (tokens_in / len(records) * m["price_input"]) / 1e6
        paid = std * m["discount"] + std_extra
        out["models"][name] = {"standard_usd": round(std + std_extra, 2), "expected_paid_usd": round(paid, 2)}
        total += paid
    out["expected_paid_total_usd"] = round(total, 2)
    return out


class Spend:
    """Running spend from billed tokens, persisted so reruns keep the total."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.path = RUN_DIR / "spend.json"
        self.data = json.loads(self.path.read_text()) if self.path.exists() else {}

    def add(self, model, tier, tokens_in, tokens_out, cache_read=0, cache_write=0):
        """tokens_in: uncached input tokens. standard_usd = same call at Standard
        tier without discounts or caching (what a reader without them would pay)."""
        m = self.cfg["models"][model]
        pin, pout = m["price_input"], m["price_output"]
        std = ((tokens_in + cache_read + cache_write) * pin + tokens_out * pout) / 1e6
        paid = (tokens_in * pin + cache_read * pin * m.get("cache_read_factor", 1.0)
                + cache_write * pin * m.get("cache_write_factor", 1.0) + tokens_out * pout) / 1e6
        if tier in ("flex", "batch"):
            paid *= m["discount"]
        d = self.data.setdefault(model, {"input_tokens": 0, "output_tokens": 0, "paid_usd": 0.0,
                                         "standard_usd": 0.0, "calls": 0, "tiers": {}})
        d.setdefault("cache_read_tokens", 0)
        d.setdefault("cache_write_tokens", 0)
        d["input_tokens"] += tokens_in
        d["cache_read_tokens"] += cache_read
        d["cache_write_tokens"] += cache_write
        d["output_tokens"] += tokens_out
        d["paid_usd"] += paid
        d["standard_usd"] += std
        d["calls"] += 1
        d["tiers"][tier] = d["tiers"].get(tier, 0) + 1
        return paid

    def total(self):
        return sum(v["paid_usd"] for v in self.data.values())

    def save(self):
        self.path.write_text(json.dumps(self.data, indent=1), encoding="utf-8")


# ---- parsing -----------------------------------------------------------------

# First standalone A/B, then (optionally) the first number within 24 characters.
_ANS = re.compile(r"(?<![A-Za-z])([AB])(?![A-Za-z])(?:[^0-9]{0,24}?(\d{1,3}(?:\.\d+)?))?")


def parse(text: str):
    """(predicted_label, confidence) or None. Confidence clamped to (0.5, 1]."""
    if not text:
        return None
    t = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    m = _ANS.search(t)
    if not m:
        return None
    conf = float(m.group(2)) if m.group(2) else 100.0
    conf = min(100.0, max(50.5, conf)) / 100.0
    return (1 if m.group(1) == "B" else 0), conf


def prob_b(parsed, y):
    """P(option B). Unparseable: counted wrong with near-zero confidence."""
    if parsed is None:
        return 0.49 if y == 1 else 0.51
    label, conf = parsed
    return conf if label == 1 else 1.0 - conf


# ---- Bedrock calls -----------------------------------------------------------

RETRY = ("ThrottlingException", "ServiceUnavailableException", "ModelNotReadyException",
         "InternalServerException", "ModelTimeoutException")


def converse(client, model_id, prompt, max_tokens, temperature, tier=None, cache_prefix=None):
    """One Converse call; returns (text, input_tokens, output_tokens, tier_used, seconds).

    With cache_prefix, the message is [prefix, cachePoint, prompt]: the model sees
    prefix + prompt, and Bedrock bills the prefix as a cache read after the first call.
    """
    return converse_full(client, model_id, prompt, max_tokens, temperature, tier, cache_prefix)[:5]


def converse_full(client, model_id, prompt, max_tokens, temperature, tier=None, cache_prefix=None):
    """Like converse(), plus a 6th element {"read": n, "write": n} with cache tokens."""
    from botocore.exceptions import ClientError, ParamValidationError
    inference = {"maxTokens": max_tokens}
    if temperature is not None:  # some models (e.g. Claude Sonnet 5.5) reject temperature
        inference["temperature"] = temperature
    if cache_prefix is not None:
        content = [{"text": cache_prefix}, {"cachePoint": {"type": "default"}}, {"text": prompt}]
    else:
        content = [{"text": prompt}]
    kwargs = dict(modelId=model_id, system=[{"text": SYSTEM}],
                  messages=[{"role": "user", "content": content}],
                  inferenceConfig=inference)
    tiers = [tier, None] if tier else [None]
    for t in tiers:
        call = dict(kwargs)
        if t:
            call["serviceTier"] = {"type": t}
        for attempt in range(8):
            try:
                t0 = time.perf_counter()
                r = client.converse(**call)
                dt = time.perf_counter() - t0
                text = "".join(c.get("text", "") for c in r["output"]["message"]["content"])
                u = r.get("usage", {})
                cache = {"read": u.get("cacheReadInputTokens", 0) or 0,
                         "write": u.get("cacheWriteInputTokens", 0) or 0}
                return (text, u.get("inputTokens", 0), u.get("outputTokens", 0), t or "standard", dt, cache)
            except ParamValidationError:
                break  # this SDK does not know the tier parameter: fall back to standard
            except ClientError as e:
                code = e.response["Error"]["Code"]
                if code == "ValidationException" and t:
                    break  # tier not accepted for this model: fall back to standard
                if code in RETRY and attempt < 7:
                    time.sleep(min(60, 2 ** attempt))
                    continue
                raise
    raise RuntimeError("unreachable")


def temp(cfg, m):
    """Per-model temperature; a model entry with `temperature: null` sends none."""
    return m["temperature"] if "temperature" in m else cfg["temperature"]


def run_on_demand(cfg, name, records, spend, out_path, tier, log):
    m = cfg["models"][name]
    import boto3
    client = boto3.client("bedrock-runtime", region_name=cfg["region"])
    done = set()
    if out_path.exists():
        with out_path.open(encoding="utf-8") as f:
            done = {json.loads(l)["rid"] for l in f if l.strip()}
    todo = [r for r in records if r["rid"] not in done]
    suffix = " /no_think" if m.get("no_think") else ""
    cached = m["mode"] == "on_demand_cached"
    prefixes = json.loads((RUN_DIR / "prefixes.json").read_text(encoding="utf-8")) if cached else {}

    def one(r):
        if cached:  # identical text: prefix block + "\n" + case block
            return r, converse_full(client, m["model_id"], "\n" + r["case"] + suffix, m["max_tokens"],
                                    temp(cfg, m), tier, cache_prefix=prefixes[r["prefix_key"]])
        return r, converse_full(client, m["model_id"], r["prompt"] + suffix, m["max_tokens"], temp(cfg, m), tier)

    # Group by shared prefix so the cache stays warm; the first call of each group
    # runs alone (writes the cache), the rest run in parallel.
    groups = {}
    for r in todo:
        groups.setdefault(r.get("prefix_key", ""), []).append(r)
    n_done = len(done)
    with out_path.open("a", encoding="utf-8") as f, ThreadPoolExecutor(m.get("concurrency", 4)) as pool:
        def record(r, res):
            nonlocal n_done
            text, ti, to, tier_used, dt, cache = res
            spend.add(name, tier_used, ti, to, cache["read"], cache["write"])
            f.write(json.dumps({"rid": r["rid"], "text": text, "tier": tier_used, "seconds": round(dt, 3),
                                "input_tokens": ti, "output_tokens": to, "cache_read": cache["read"],
                                "cache_write": cache["write"]}) + "\n")
            n_done += 1
            if n_done % 50 == 0:
                f.flush()
                spend.save()
                log(f"{name}: {n_done}/{len(records)} done, total spend ${spend.total():.2f}")
            if spend.total() > cfg["cost_cap_usd"]:
                spend.save()
                raise SystemExit(f"cost cap ${cfg['cost_cap_usd']} reached; stopped")

        for key in sorted(groups):
            batch = groups[key]
            first, rest = batch[0], batch[1:]
            record(*one(first))
            futures = [pool.submit(one, r) for r in rest]
            try:
                for fut in as_completed(futures):
                    record(*fut.result())
            except SystemExit:
                for other in futures:
                    other.cancel()
                raise
            f.flush()
            if cached and rest and spend.data[name].get("cache_read_tokens", 0) == 0:
                spend.save()
                raise SystemExit(f"{name}: prompt caching is not taking effect (0 cache-read tokens after "
                                 f"{len(batch)} calls); stopped before paying uncached prices")
    spend.save()


def infra_outputs():
    out = {}
    for p in (Path("infra/cdk-outputs.json"), Path("infra/cdk-outputs-compute.json")):
        if p.exists():
            for stack in json.loads(p.read_text()).values():
                out.update(stack)
    return out


def batch_submit(cfg, name, records, log):
    import boto3
    m = cfg["models"][name]
    state_path = RUN_DIR / f"{name}_batch.json"
    if state_path.exists():
        return json.loads(state_path.read_text())
    outs = infra_outputs()
    bucket, role = outs.get("BucketName"), outs.get("BedrockBatchRoleArn")
    if not bucket or not role:
        raise SystemExit("bucket or Bedrock batch role not found in infra/cdk-outputs*.json; deploy first")
    stamp = time.strftime("%Y%m%d-%H%M%S")
    key = f"bedrock/input/{name}-{stamp}.jsonl"
    lines = []
    for r in records:
        body = {"anthropic_version": "bedrock-2023-05-31", "max_tokens": m["max_tokens"],
                "system": SYSTEM,
                "messages": [{"role": "user", "content": [{"type": "text", "text": r["prompt"]}]}]}
        if temp(cfg, m) is not None:
            body["temperature"] = temp(cfg, m)
        lines.append(json.dumps({"recordId": r["rid"], "modelInput": body}, ensure_ascii=False))
    s3 = boto3.client("s3", region_name=cfg["region"])
    s3.put_object(Bucket=bucket, Key=key, Body=("\n".join(lines) + "\n").encode("utf-8"))
    br = boto3.client("bedrock", region_name=cfg["region"])
    job = br.create_model_invocation_job(
        jobName=f"odm-{name.replace('_', '-')}-{stamp}", roleArn=role, modelId=m["model_id"],
        inputDataConfig={"s3InputDataConfig": {"s3Uri": f"s3://{bucket}/{key}", "s3InputFormat": "JSONL"}},
        outputDataConfig={"s3OutputDataConfig": {"s3Uri": f"s3://{bucket}/bedrock/output/"}},
        timeoutDurationInHours=24, tags=[{"key": "project", "value": "odm"}])
    state = {"job_arn": job["jobArn"], "bucket": bucket, "input_key": key, "submitted": stamp}
    state_path.write_text(json.dumps(state, indent=1))
    log(f"{name}: batch job submitted ({len(records)} records)")
    return state


def batch_collect(cfg, name, spend, out_path, log):
    """Return True when outputs are collected; False while the job is still running."""
    import boto3
    state = json.loads((RUN_DIR / f"{name}_batch.json").read_text())
    br = boto3.client("bedrock", region_name=cfg["region"])
    job = br.get_model_invocation_job(jobIdentifier=state["job_arn"])
    status = job["status"]
    log(f"{name}: batch status {status}")
    if status in ("Submitted", "Validating", "Scheduled", "InProgress", "Stopping"):
        return False
    if status not in ("Completed", "PartiallyCompleted"):
        raise SystemExit(f"{name} batch job ended with status {status}: {job.get('message', '')}")
    if out_path.exists():
        return True
    s3 = boto3.client("s3", region_name=cfg["region"])
    job_id = state["job_arn"].rsplit("/", 1)[-1]
    prefix = f"bedrock/output/{job_id}/"
    keys = [o["Key"] for o in s3.list_objects_v2(Bucket=state["bucket"], Prefix=prefix).get("Contents", [])
            if o["Key"].endswith(".jsonl.out")]
    with out_path.open("w", encoding="utf-8") as f:
        for key in keys:
            body = s3.get_object(Bucket=state["bucket"], Key=key)["Body"].read().decode("utf-8")
            for line in body.splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                mo = rec.get("modelOutput") or {}
                text = "".join(c.get("text", "") for c in mo.get("content", []) if isinstance(c, dict))
                u = mo.get("usage", {})
                ti, to = u.get("input_tokens", 0), u.get("output_tokens", 0)
                spend.add(name, "batch", ti, to)
                f.write(json.dumps({"rid": rec["recordId"], "text": text, "tier": "batch",
                                    "input_tokens": ti, "output_tokens": to,
                                    "error": rec.get("error")}) + "\n")
    spend.save()
    log(f"{name}: collected batch outputs; total spend ${spend.total():.2f}")
    return True


# ---- evaluation ----------------------------------------------------------------

def evaluate(cfg):
    records = {r["rid"]: r for r in load_prompts()}
    train_labels = {}
    for task, unit, train, _ in units():
        train_labels[(task, unit)] = [s.answer_idx for s in train]
    spend = json.loads((RUN_DIR / "spend.json").read_text()) if (RUN_DIR / "spend.json").exists() else {}
    report = {"protocol": "few-shot (4 per class from the training split), letter + stated confidence",
              "config": {k: v for k, v in cfg.items() if k != "models"},
              "models": {}}
    for name, m in cfg["models"].items():
        path = RUN_DIR / name / "outputs.jsonl"
        if not path.exists():
            continue
        with path.open(encoding="utf-8") as f:
            outs = {o["rid"]: o for o in (json.loads(l) for l in f if l.strip())}
        groups, parsed_n, total_n = {}, 0, 0
        correct_by_id = {}
        missing = 0
        # Score every prepared record; a missing reply (e.g. a partially completed
        # batch job) counts as unparseable, i.e. wrong, so it cannot inflate accuracy.
        for rid, r in records.items():
            o = outs.get(rid)
            missing += o is None
            pr = parse(o.get("text", "")) if o else None
            total_n += 1
            parsed_n += pr is not None
            p = prob_b(pr, r["y"])
            groups.setdefault((r["task"], r["unit"], r["split"]), ([], []))
            groups[(r["task"], r["unit"], r["split"])][0].append(r["y"])
            groups[(r["task"], r["unit"], r["split"])][1].append(p)
            correct_by_id[(r["task"], r["unit"], r["split"], r["sample_id"])] = (int(p >= 0.5) == r["y"], r)
        res = {"model_id": m["model_id"], "role": m["role"], "price_source": m["price_source"],
               "temperature": temp(cfg, m) if temp(cfg, m) is not None else "model default (parameter not accepted)",
               "parsed_fraction": round(parsed_n / total_n, 4) if total_n else None,
               "missing_replies": missing, "tasks": {}}
        for task in ("T4_yang_validity", "T1_soft_failure"):
            keys = sorted(k for k in groups if k[0] == task)
            if not keys:
                continue
            per_unit = {}
            for (t, unit, split) in keys:
                y, p = groups[(t, unit, split)]
                rep = M.binary_report(y, p, train_labels[(t, unit)])
                if split == "test" and task == "T1_soft_failure":
                    acc = lambda a, b: M.accuracy(a, [1 if q >= 0.5 else 0 for q in b])  # noqa: E731
                    rep["accuracy_ci95"] = M.bootstrap_ci(y, p, acc, n_boot=1000, seed=SEED)
                    rep["coverage_accuracy"] = M.coverage_accuracy(y, p)
                per_unit.setdefault(unit, {})[split] = rep
            entry = {"per_unit": per_unit}
            if task == "T4_yang_validity":
                for split in ("test", "robustness_test"):
                    vals = [u[split] for u in per_unit.values() if split in u]
                    if vals:
                        entry[split] = {k: M.mean_ci95([v[k] for v in vals if v.get(k) is not None])
                                        for k in ("accuracy", "macro_f1", "baseline_adjusted", "ece", "auroc")
                                        if all(v.get(k) is not None for v in vals)}
                # Paired robustness: of originals answered correctly, how many stay correct when injected.
                kept = flipped = 0
                for (t, unit, split, sid), (ok, r) in correct_by_id.items():
                    if t != task or split != "robustness_test" or not r.get("original_id"):
                        continue
                    orig = correct_by_id.get((t, unit, "test", r["original_id"]))
                    if orig and orig[0]:
                        kept += ok
                        flipped += not ok
                entry["injection_ignored_fraction"] = (round(kept / (kept + flipped), 4)
                                                      if kept + flipped else None)
            else:
                entry["test"] = per_unit["single"]["test"]
            res["tasks"][task] = entry
        s = spend.get(name)
        if s:
            n = s["calls"] or 1
            res["cost"] = {"paid_usd": round(s["paid_usd"], 4),
                           "standard_uncached_usd": round(s["standard_usd"], 4),
                           "mode": m["mode"], "tiers": s["tiers"], "input_tokens": s["input_tokens"],
                           "cache_read_tokens": s.get("cache_read_tokens", 0),
                           "cache_write_tokens": s.get("cache_write_tokens", 0),
                           "output_tokens": s["output_tokens"],
                           "usd_per_1k_paid": round(s["paid_usd"] / n * 1000, 4),
                           "usd_per_1k_standard": round(s["standard_usd"] / n * 1000, 4)}
        lat = RUN_DIR / name / "latency.json"
        if lat.exists():
            res["latency_standard_tier"] = json.loads(lat.read_text())
        report["models"][name] = res
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    return report


# ---- driver --------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["prepare", "all", "evaluate"])
    ap.add_argument("--poll-hours", type=float, default=8.0)
    a = ap.parse_args(argv)
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    logf = (RUN_DIR / "log.txt")
    RUN_DIR.mkdir(parents=True, exist_ok=True)

    def log(msg):
        line = time.strftime("%H:%M:%S ") + msg
        print(line, flush=True)
        with logf.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    if a.step == "evaluate":
        evaluate(cfg)
        return 0
    records = prepare(cfg)
    est = estimate(cfg, records)
    (RUN_DIR / "estimate.json").write_text(json.dumps(est, indent=1))
    log(f"prepared {len(records)} records; expected paid total ${est['expected_paid_total_usd']} "
        f"(cap ${cfg['cost_cap_usd']})")
    if a.step == "prepare":
        return 0
    if est["expected_paid_total_usd"] > cfg["cost_cap_usd"]:
        raise SystemExit("estimate exceeds the cost cap; nothing sent")
    import boto3
    spend = Spend(cfg)
    client = boto3.client("bedrock-runtime", region_name=cfg["region"])

    # 1. smoke test at Standard tier
    smoke_ids = [r for r in records if r["split"] == "test"][:: max(1, len(records) // 50)][: cfg["smoke_samples"]]
    for name, m in cfg["models"].items():
        path = RUN_DIR / name / "smoke.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            continue
        rows, ok = [], 0
        suffix = " /no_think" if m.get("no_think") else ""
        for r in smoke_ids:
            text, ti, to, tier, dt = converse(client, m["model_id"], r["prompt"] + suffix, m["max_tokens"],
                                              temp(cfg, m))
            spend.add(name, tier, ti, to)
            ok += parse(text) is not None
            rows.append({"rid": r["rid"], "text": text, "seconds": round(dt, 3)})
        spend.save()
        path.write_text("\n".join(json.dumps(x) for x in rows) + "\n", encoding="utf-8")
        log(f"smoke {name}: {ok}/{len(rows)} replies parsed; e.g. {rows[0]['text']!r}")
        if ok < len(rows) - 1:
            raise SystemExit(f"smoke test failed for {name}: replies not in the requested format")

    # Estimated tokens of the calls already billed (smoke + an earlier 34-call latency
    # sample), used to calibrate the chars-per-token estimate against billed tokens.
    test_recs = [r for r in records if r["split"] == "test"]
    est_tok = lambda rs: sum((len(SYSTEM) + len(r["prompt"])) / CHARS_PER_TOKEN for r in rs)  # noqa: E731
    calib = json.loads((RUN_DIR / "calibration.json").read_text()) if (RUN_DIR / "calibration.json").exists() else {}
    for name in cfg["models"]:
        if name not in calib and name in spend.data:
            old_lat = test_recs[1:: max(1, len(records) // cfg["latency_sample"])][: cfg["latency_sample"]]
            calib[name] = {"est_tokens": est_tok(smoke_ids) + est_tok(old_lat),
                           "billed_tokens": spend.data[name]["input_tokens"]}
    (RUN_DIR / "calibration.json").write_text(json.dumps(calib, indent=1))

    # 2. latency sample at Standard tier (Flex and Batch add queueing delay)
    stride = max(1, len(test_recs) // cfg["latency_sample"])
    lat_ids = test_recs[1::stride][: cfg["latency_sample"]]
    for name, m in cfg["models"].items():
        path = RUN_DIR / name / "latency.json"
        if path.exists() and json.loads(path.read_text()).get("n", 0) >= cfg["latency_sample"]:
            continue
        secs = []
        suffix = " /no_think" if m.get("no_think") else ""
        for r in lat_ids:
            _t, ti, to, tier, dt = converse(client, m["model_id"], r["prompt"] + suffix, m["max_tokens"],
                                            temp(cfg, m))
            spend.add(name, tier, ti, to)
            secs.append(dt)
            calib.setdefault(name, {"est_tokens": 0.0, "billed_tokens": 0})
            calib[name]["est_tokens"] += est_tok([r])
            calib[name]["billed_tokens"] += ti
        spend.save()
        (RUN_DIR / "calibration.json").write_text(json.dumps(calib, indent=1))
        s = sorted(secs)
        path.write_text(json.dumps({"n": len(s), "median_s": statistics.median(s),
                                    "p95_s": s[int(0.95 * (len(s) - 1))], "tier": "standard",
                                    "note": "sequential single requests from the development machine"},
                                   indent=1))
        log(f"latency {name}: median {statistics.median(s):.2f}s over {len(s)} calls")

    # Projection from billed tokens: stop before the large jobs if it would pass the cap.
    full_est = est_tok(records)
    proj = {}
    for name, m in cfg["models"].items():
        c = calib.get(name)
        ratio = c["billed_tokens"] / c["est_tokens"] if c and c["est_tokens"] else 1.5
        done_path = RUN_DIR / name / "outputs.jsonl"
        if m["mode"] == "batch" and (RUN_DIR / f"{name}_batch.json").exists():
            remaining = 1.0  # submitted already; bill arrives on collection
        elif done_path.exists():
            with done_path.open(encoding="utf-8") as f:
                remaining = 1.0 - sum(1 for _ in f) / len(records)
        else:
            remaining = 1.0
        tok_in = full_est * ratio * remaining
        tok_out = len(records) * remaining * m["max_tokens"]
        if m["mode"] == "on_demand_cached":
            # cases at full price, shared prefixes as cache reads, one cache write per unit
            prefixes = json.loads((RUN_DIR / "prefixes.json").read_text(encoding="utf-8"))
            case_tok = sum(len(r["case"]) for r in records) / CHARS_PER_TOKEN * ratio * remaining
            pre_tok = sum(len(prefixes[r["prefix_key"]]) for r in records) / CHARS_PER_TOKEN * ratio * remaining
            write_tok = sum(len(p) for p in prefixes.values()) / CHARS_PER_TOKEN * ratio
            usd = (case_tok * m["price_input"] + pre_tok * m["price_input"] * m["cache_read_factor"]
                   + write_tok * m["price_input"] * m["cache_write_factor"] + tok_out * m["price_output"]) / 1e6
            # safety margin: if caching misses, cost rises toward the uncached figure
            uncached = (tok_in * m["price_input"] + tok_out * m["price_output"]) / 1e6
        else:
            rate = m["discount"] if m["mode"] == "batch" or m.get("service_tier") else 1.0
            usd = (tok_in * m["price_input"] + tok_out * m["price_output"]) / 1e6 * rate
            uncached = usd / rate
        proj[name] = {"tokens_per_char_ratio": round(ratio, 3), "projected_input_tokens": int(tok_in),
                      "projected_paid_usd": round(usd, 2), "if_no_discount_or_cache_usd": round(uncached, 2)}
    projected_total = spend.total() + sum(p["projected_paid_usd"] for p in proj.values())
    (RUN_DIR / "projection.json").write_text(json.dumps({"spent_usd": round(spend.total(), 2), "models": proj,
                                                         "projected_total_usd": round(projected_total, 2),
                                                         "cap_usd": cfg["cost_cap_usd"]}, indent=1))
    log(f"projection from billed tokens: spent ${spend.total():.2f}, projected total ${projected_total:.2f} "
        f"(cap ${cfg['cost_cap_usd']}); " + ", ".join(f"{n} ${p['projected_paid_usd']}" for n, p in proj.items()))
    if projected_total > cfg["cost_cap_usd"]:
        raise SystemExit("projected cost exceeds the cap; large jobs not sent")

    # 3. full runs
    for name, m in cfg["models"].items():
        out_path = RUN_DIR / name / "outputs.jsonl"
        if m["mode"] == "batch":
            batch_submit(cfg, name, records, log)
        else:
            run_on_demand(cfg, name, records, spend, out_path, m.get("service_tier"), log)
    deadline = time.time() + a.poll_hours * 3600
    for name, m in cfg["models"].items():
        if m["mode"] != "batch":
            continue
        out_path = RUN_DIR / name / "outputs.jsonl"
        while not batch_collect(cfg, name, spend, out_path, log):
            if time.time() > deadline:
                log(f"{name}: batch still running; rerun `python -m odm.baselines.llm all` later to collect")
                return 3
            time.sleep(300)
    report = evaluate(cfg)
    log("evaluated: " + json.dumps({n: {t: round(v["test"]["accuracy"]["mean"]
                                              if isinstance(v["test"]["accuracy"], dict) else v["test"]["accuracy"], 4)
                                        for t, v in r["tasks"].items()} for n, r in report["models"].items()}))
    log(f"total spend ${Spend(cfg).total():.2f}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except BaseException as exc:  # keep the reason in the run log, then re-raise
        import traceback
        if not isinstance(exc, SystemExit) or exc.code not in (0, 3, None):
            RUN_DIR.mkdir(parents=True, exist_ok=True)
            with (RUN_DIR / "log.txt").open("a", encoding="utf-8") as f:
                f.write(time.strftime("%H:%M:%S ") + "STOPPED: " +
                        (str(exc) if isinstance(exc, SystemExit) else traceback.format_exc()[-1500:]) + "\n")
        raise

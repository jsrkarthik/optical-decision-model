"""Tokenizer check for the configured backbone (task 2.1) and prompt token counts.

Usage:  python -m odm.tokcheck --recipe recipes/odm-v1.yaml --out results/tokenizer_check.json

Fails (exit 2) if either answer code is not exactly one token at the readout
position. Downloads only tokenizer files at the pinned revision, not weights.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

from odm.recipe import load_recipe
from odm.render import ANSWER_CODES, Sample, TokenizerCheckError, code_token_ids, render_prompt

BENCHMARKS = {"T4_yang_validity": "data/benchmarks/t4_yang", "T1_soft_failure": "data/benchmarks/t1_softfail"}
EXTRA = {"T4_yang_validity": ["robustness_test"]}
SPLITS = ["train", "dev_select", "dev_calib", "test"]


def token_stats(lengths):
    s = sorted(lengths)
    return {"n": len(s), "mean": round(statistics.mean(s), 1), "p50": s[len(s) // 2],
            "p95": s[int(0.95 * (len(s) - 1))], "max": s[-1], "total": sum(s)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--recipe", default="recipes/odm-v1.yaml")
    ap.add_argument("--out", default="results/tokenizer_check.json")
    a = ap.parse_args(argv)
    from transformers import AutoTokenizer

    r = load_recipe(a.recipe)
    tok = AutoTokenizer.from_pretrained(r.backbone.hf_id, revision=r.backbone.revision or None)
    encode = lambda s: tok.encode(s, add_special_tokens=False)  # noqa: E731
    report = {"hf_id": r.backbone.hf_id, "revision": r.backbone.revision, "codes": list(ANSWER_CODES)}
    try:
        ids = code_token_ids(encode)
        report.update(single_token=True, code_token_ids=ids,
                      code_tokens=[tok.convert_ids_to_tokens(i) for i in ids])
    except TokenizerCheckError as e:
        report.update(single_token=False, error=str(e))

    report["prompt_tokens"] = {}
    for task in r.tasks:
        root = Path(BENCHMARKS[task])
        folds = sorted(root.glob("fold_*"))
        if folds:
            # Every sample is in exactly one test fold: union of test files = all samples.
            per = {}
            for split in ["test"] + EXTRA.get(task, []):
                prompts = []
                for d in folds:
                    p = d / f"{split}.jsonl"
                    if p.exists():
                        with p.open(encoding="utf-8") as f:
                            prompts += [render_prompt(Sample.from_json(l)) for l in f if l.strip()]
                per[f"all_folds_{split}"] = (token_stats([len(encode(x)) for x in prompts])
                                             if prompts else {"n": 0})
            report["prompt_tokens"][task] = per
            continue
        per = {}
        for split in SPLITS + EXTRA.get(task, []):
            p = root / f"{split}.jsonl"
            if not p.exists():
                continue
            with p.open(encoding="utf-8") as f:
                prompts = [render_prompt(Sample.from_json(l)) for l in f if l.strip()]
            if not prompts:
                per[split] = {"n": 0}
                continue
            per[split] = token_stats([len(encode(x)) for x in prompts])
        report["prompt_tokens"][task] = per

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("single_token", "code_token_ids")
                      if k in report}))
    return 0 if report["single_token"] else 2


if __name__ == "__main__":
    sys.exit(main())

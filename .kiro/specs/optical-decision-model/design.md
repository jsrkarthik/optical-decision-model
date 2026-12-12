# Design: Optical Decision Model Experiments on AWS

> **v2 note (supersedes scope statements below).** The first paper is binary-only
> (Task A YANG validity, Task B QoT feasibility or binarized soft-failure, plus one
> combined model). Multi-class, Score, distillation, shared-state runner and
> ranking are in Phase 2 of tasks.md. Requirements R4 (all baselines mandatory,
> including large and mid-size LLM few-shot), R6 (validation protocol) and R7
> (cost/footprint metrics) are authoritative. Data comes from `make ingest`
> (`datasets.yaml`), which reports NEEDS_MANUAL items in `data/raw/DATA_STATUS.md`.

## Overview
A single resumable pipeline: ingest public data, render decision requests,
run baselines and a go/no-go gate, specialize a backbone with LoRA, calibrate,
evaluate, and emit paper artifacts. Everything is driven by a recipe file.

## Architecture

```mermaid
flowchart TD
    R[Recipe YAML in S3] --> SF[Step Functions workflow]
    SF --> ING[Ingest - SageMaker Processing]
    ING --> RAW[(S3 raw + PROVENANCE.json)]
    RAW --> REN[Render + split - Processing]
    GEN[YANG generator - Processing] --> REN
    REN --> DS[(S3 datasets: train/dev/test jsonl)]
    DS --> BASE[Baselines - Processing CPU]
    BASE --> GATE{Go/no-go gate report}
    GATE --> TRAIN[LoRA training - SageMaker Training, Spot GPU]
    DS --> TRAIN
    TRAIN --> CAL[Strength select + temperature fit]
    CAL --> EXP[Merge + export + readout verification]
    EXP --> EVAL[Evaluation + latency - GPU and CPU]
    BASE --> EVAL
    EVAL --> RES[(results/results.json + manifests)]
    RES --> PAPER[Paper artifacts: LaTeX tables, figures]
    PAPER --> REL[Release package]
    SF --> CW[CloudWatch logs + alarms]
    BUD[AWS Budgets cap] -.-> SF
```

## Components

### Recipe (single source of truth)
```yaml
name: odm-v1
seed_list: [11, 22, 33]
backbone:
  hf_id: <set-after-license-check>   # configurable
  dtype: bfloat16
tasks: [T1_soft_failure, T2_qot, T3_pon_fault, T4_yang_validity]
render:
  summarizer_version: v1
  answer_codes: {binary: [A, B], choice: [A, B, C, D, E, F]}
lora:
  rank: 16
  alpha: 32
  target_modules: [q_proj, k_proj, v_proj, o_proj]
  lr: 2.0e-4
  epochs: 3
  strength_candidates: [0.5, 0.75, 1.0, 1.25]
calibration: {per_answer_type: true, fit_split: dev}
gate: {margin_pp: 2.0, ci: 0.95}
compute:
  train_instance: ml.g5.2xlarge      # confirm quota
  use_spot: true
  max_runtime_hours: 6
  eval_cpu_instance: ml.c6i.4xlarge
datasets:
  - {id: soft_failure_mendeley, license_check: required}
  - {id: hhi_qot, license_check: required, manual_request: possible}
  - {id: hhi_olt_otdr, license_check: required, manual_request: possible}
  - {id: yang_openroadm_tapi, license_check: required}
```

### Ingest
- Downloads over HTTPS inside a Processing job with outbound access; writes
  `raw/<id>/` and `PROVENANCE.json` (url, date, sha256, license).
- Datasets needing manual request produce a `NEEDS_MANUAL.json` marker.

### Render and split
- `render(sample) -> {prompt, options, answer_idx, group_id}`.
- Summarizer for numeric windows: mean, min, max, slope, last-vs-first delta,
  fraction out of nominal range. Deterministic, versioned.
- Split by `group_id`: lightpath ID (T1, T2), testbed/ONU configuration (T3),
  YANG module family (T4). Fractions in recipe; dev and test are disjoint.
- Tokenizer check: every option code must tokenize to exactly one token.

### T4 YANG generator
- Inputs: public OpenROADM and TAPI YANG modules.
- Build valid instance configs from schema (defaults and in-range values).
- Mutation operators: `range`, `enum`, `mandatory_missing`, `leafref_broken`,
  `must_violation`, `type_mismatch`. Each applied alone and in pairs.
- Label with pyang/yangson validation. Store `violated_constraint`.
- Hand-labeled slice (target a small number, e.g. 100-200) for intent-level
  and cross-module cases the validator cannot decide, stored separately.

### Baselines
- Majority; validator/rule baseline where applicable (T4 validator is an upper
  reference for validator-labelable cases, so report it but do not treat it as
  a competitor on the validator-labeled slice, where it is exact by construction);
  gradient boosting on structured features (T1-T3); unspecialized backbone with
  identical readout; optional large general LLM free-form via Amazon Bedrock
  (config-gated, cost-capped).
- Important: on T4 the validator-labeled slice measures imitation. The headline
  T4 result is the hand-labeled slice and unseen-module generalization.

### Training
- SageMaker Training with a custom container (ECR): Transformers + PEFT.
- Readout: take the last-position hidden state, project onto rows of the output
  matrix for the answer codes only, apply the backbone's output transform,
  softmax with temperature 1 during training.
- Loss: CE over permitted answers; Score tasks add lambda * expected-value error.
- Checkpoints to S3 every N steps for Spot resume.

### Strength selection and calibration
- Evaluate each sigma in the candidate set on dev; pick best dev macro-F1.
- Fit one temperature per answer type on dev by minimizing NLL.
- Held-out test is untouched until final evaluation.

### Export and verification
- Merge the adapter at the selected sigma, save the model, then assert option-only
  readout equals full-vocabulary readout within tolerance on a sample.

### Evaluation
- Metrics: accuracy, macro-F1, ECE (test and dev reported separately), coverage
  vs accuracy, per-mutation and per-class breakdowns.
- Latency/throughput: GPU and CPU instances, warm-up, median over batches.
- Optional stretch: shared-state multi-question latency with prefix reuse.
- Seeds: 3 per recipe. Report mean and 95% CI.

### Gate
- `gate_report.json` from baselines alone, before training, then final
  `wins/ties/loses` per task using the pre-registered margin and CI.

### Paper artifacts
- `make_paper.py` reads only `results/results.json` and writes LaTeX tables,
  figures, and the appendix. Claims text templates are conditioned on gate
  status, so a negative result cannot produce superiority wording.

## S3 layout
```
s3://<project>-odm/
  recipes/            raw/<dataset>/        datasets/<task>/{train,dev,test}.jsonl
  baselines/          runs/<run_id>/{adapter,merged,calibration.json,manifest.json}
  results/results.json  paper/{tables,figures}  release/
```

## Data models
- `Sample`: id, task, group_id, state_text, question, options[], answer_idx, meta.
- `Manifest`: git_commit, recipe_hash, data_hashes, seed, versions, instance,
  runtime_s, est_cost_usd.
- `ResultRow`: task, method, seed, metric, value, ci_low, ci_high, split, manifest_hash.

## Infrastructure (AWS CDK, Python)
- Stacks: `Storage` (private encrypted S3, lifecycle), `Compute` (ECR repo,
  SageMaker execution role, least-privilege policies), `Orchestration`
  (Step Functions, CloudWatch alarms), `Cost` (AWS Budget with alert and stop
  actions, max instance counts).
- GPU quota is a prerequisite. New accounts often have zero GPU quota; the
  workflow checks quota on start and fails with the exact request to file.

## Error handling
- Ingestion: per-dataset failure isolation; manual-request datasets skipped, not fatal.
- Training: Spot interruption resumes from checkpoint; runtime cap stops runaway jobs.
- Verification failure (readout mismatch) blocks export and evaluation.

## Testing strategy
- Unit: renderer (single-token codes), summarizer determinism, mutation
  operators, split disjointness (assert no group in two splits), ECE and
  coverage-accuracy math against hand-computed cases.
- Integration: tiny end-to-end run on a 200-sample subset with a very small
  backbone on CPU/one cheap GPU before any full run.
- Reproducibility: same recipe and seed twice, metrics within tolerance.

## Known risks (carry into the paper's limitations)
- Simulated or testbed data may not transfer to production networks.
- T4 labels come from a validator; model may only imitate it. Hence the
  hand-labeled slice and unseen-module split.
- Classical models may match or beat the decision model on numeric tasks
  (T1-T3). That outcome is acceptable and reportable.
- Dataset licenses and availability are unverified until the ingest job runs.

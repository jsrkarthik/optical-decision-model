# Implementation Plan (v2, binary-first)

Start here: run `make ingest`, read `data/raw/DATA_STATUS.md`, then work the
tasks in order. Do tasks that do not need missing data; report missing data to
the user instead of guessing. Stop at 6.6.

- [ ] 1. Foundation
  - [x] 1.1 Run `make ingest` (already implemented in `src/odm/ingest.py`); show the user DATA_STATUS.md and list anything marked NEEDS_MANUAL with its steps
  - [x] 1.2 Repo layout, pinned dependencies, recipe schema, manifest writer, unit tests
  - [x] 1.3 CDK: private encrypted S3, AWS Budget (alerts ~$50/$150/$300), ECR, SageMaker role
  - [x] 1.4 GPU quota check script; report the exact quota to request
  - _Requirements: 1.1, 1.2, 9.1, 9.2, 9.3, 9.4_

- [ ] 2. Rendering and splits
  - [x] 2.1 Binary renderer with single-token A/B check (re-run the check with the real tokenizer once the backbone is chosen)
  - [x] 2.2 Deterministic numeric-window summarizer (versioned)
  - [x] 2.3 Group-based splitter with disjointness assertions
  - _Requirements: 2.1, 2.2_

- [ ] 3. Task A: YANG validity benchmark (data already available)
  - [x] 3.1 Parse public OpenROADM and TAPI modules (yangson); build valid configs
  - [x] 3.2 Mutation operators (single and paired) with violated-constraint labels (must_violation yields almost no samples; limitation)
  - [x] 3.3 Module-family split; class and mutation statistics (data/benchmarks/t4_yang/stats.json)
  - [x] 3.4 Embedded-instruction robustness slice
  - [ ] 3.5 Hand-labeled intent/cross-module slice template; ask the user to supply cases (template written; waiting for cases)
  - [x] 3.6 Unit tests per mutation operator
  - _Requirements: 3.1-3.5_

  - Protocol note (pre-registered before any language-model result): Task A uses 5-fold
    grouped cross-validation by module family (src/odm/split.py kfold_splits). Every
    family is the test set exactly once; dev_select and dev_calib come from the other
    folds, filled with the smallest families first. Results are reported as the mean
    and 95% CI across folds. LLM few-shot baselines are run once per sample, with
    examples drawn only from that sample's training folds. Benchmark cleaned of
    surface cues (contrast pairs, randomized type-mismatch values) before any
    language-model run; the TF-IDF baseline is kept as a shortcut detector.

- [ ] 4. Task B data (only if HHI QoT or Mendeley data is present)
  - [x] 4.1 Read DATA_STATUS.md; if HHI QoT is NEEDS_MANUAL and Mendeley is present, use Mendeley binarized (failure vs none); if neither, STOP and ask the user for files (HHI QoT missing; Mendeley used)
  - [x] 4.2 Render, split by lightpath/group, unit tests (grouped by lightpath length; data/benchmarks/t1_softfail)
  - _Requirements: 1.4, 2.1, 2.2_

- [ ] 5. Metrics and validation harness
  - [x] 5.1 Metrics: accuracy, macro-F1, baseline-adjusted score, AUROC, ECE, coverage-accuracy; unit tests against hand-computed values
  - [x] 5.2 Evaluation snapshot freeze (data hashes, code commit, date) (results/eval_snapshot.json; git commit "unknown" until Git is installed, code tree hash recorded)
  - [x] 5.3 Cost/footprint measurement harness (latency, throughput, memory, size, $/1k decisions)
  - _Requirements: 6.1, 6.3, 6.4, 6.6, 6.8, 7.1_

- [ ] 6. Baselines and gate
  - [ ] 6.1 Majority, rule/validator, gradient boosting (tuned on dev only)
  - [ ] 6.2 Unspecialized backbone with identical option-only readout
  - [ ] 6.3 Large and mid-size LLM few-shot via Bedrock, cost-capped; record exact prompts
  - [ ] 6.4 Cost/footprint for every baseline
  - [ ] 6.5 `gate_report.json`
  - [ ] 6.6 STOP. Show the user the gate report and wait for approval before any GPU training
  - _Requirements: 4.1-4.3, 8.1_

- [ ] 7. Specialization (after approval)
  - [ ] 7.1 Training container (Transformers + PEFT), ECR push
  - [ ] 7.2 Option-only readout and loss
  - [ ] 7.3 Training entrypoint with Spot checkpoint/resume
  - [ ] 7.4 Strength selection (dev) and temperature fit (separate dev split)
  - [ ] 7.5 Merge, export, readout-equivalence check (report max score difference)
  - [ ] 7.6 Smoke test on 200 samples with a tiny model
  - [ ] 7.7 Train per-task models A and B, then combined model C. Task A: 5 folds x 1 seed (grouped CV by module family, see protocol note); Task B: 3 seeds on its single split
  - _Requirements: 5.1-5.4, 6.7_

- [ ] 8. Orchestration
  - [ ] 8.1 Step Functions workflow with retries and runtime caps
  - [ ] 8.2 CloudWatch alarms and budget stop actions
  - _Requirements: 9.2_

- [ ] 9. Evaluation and results
  - [ ] 9.1 Evaluate all methods on identical test splits, plus before-adaptation backbone comparison
  - [ ] 9.2 Robustness, hand-labeled slice, held-out ECE (dev ECE labeled separately)
  - [ ] 9.3 Serving runs (GPU and CPU), medians after warm-up
  - [ ] 9.4 Aggregate across seeds with 95% CIs into `results/results.json`
  - [ ] 9.5 wins/ties/loses classification
  - _Requirements: 6.1-6.8, 7.1-7.3, 8.2, 8.3_

- [ ] 10. Paper artifacts and release
  - [ ] 10.1 `make_paper.py`: LaTeX tables, Pareto/coverage/reliability figures, appendix from results.json only
  - [ ] 10.2 Claim text conditioned on gate status
  - [ ] 10.3 Release package, dataset list with licenses, reproduction README
  - [ ] 10.4 Re-run one recipe with the same seed; confirm metrics match within tolerance
  - _Requirements: 8.4, 9.1, 10.1, 10.2_

---

# Phase 2 (deferred from v1, not dropped)

Do these only after the binary results (tasks 1-10) are in and reviewed.

- [ ] P2.1 Multi-class Choice tasks: soft-failure cause (no failure / ECL / EDFA / NLI) from the Mendeley set
- [ ] P2.2 PON fault class (6 classes: feeder/distribution tap or cut, unplugged ONU, powered-off ONU) from the HHI OLT-OTDR set; needs OTDR trace summarizer
- [ ] P2.3 Score answer type: severity rating for YANG changes or alarms, with the expected-value loss term
- [ ] P2.4 Distillation: compact model learns from a larger teacher decision model (mixture of labels and teacher probabilities)
- [ ] P2.5 Shared-state multi-question runner: one network snapshot, many questions, prefix reuse; measure the speedup over independent requests on matched workloads
- [ ] P2.6 Candidate-cause ranking: score root-cause candidates against an alarm burst, evaluated like passage ranking (nDCG)
- [ ] P2.7 Long-context state: whole-network snapshots as the decision state
- [ ] P2.8 Simulator-generated data (for example fault injection with an open optical simulator) for real-world transfer tests
- [ ] P2.9 Lab or shadow-mode pilot on real equipment (only with the required approvals)

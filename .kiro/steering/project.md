# Project steering: Optical Decision Model (research paper)

## Purpose
Produce reproducible, citable results for a research paper on specialized
decision models for optical/telecom network operations. The paper's claim is
only what `results/results.json` supports. Never write a claim, number, or
table into the paper that is not generated from that file.

## Method (fixed)
- A decision request is a state `s` plus a question `q` with K permitted
  answers. Each answer has a single-token code (A, B, C ...).
- The model's final hidden state is projected onto only the output-matrix rows
  of the answer codes. Softmax with a calibration temperature gives the
  decision distribution. No new classification head.
- Adaptation uses LoRA on a frozen open-weights backbone.
- Loss: cross-entropy over permitted answers (+ expected-value penalty for
  Score tasks).
- After training: select adapter strength on a dev split, then fit the
  calibration temperature per answer type on a dev split.

## Honesty rules
- Always run classical baselines (majority, rule-based, gradient boosting).
  If a classical baseline matches or beats the decision model on a task,
  report that plainly. Negative results are publishable here.
- Calibration (ECE) is reported on a held-out test split, never on the split
  used to fit temperature.
- Test splits are by group (YANG module, topology, lightpath), never random
  rows, to prevent leakage.
- Record license and source URL for every dataset. Do not redistribute data
  whose license does not allow it; publish generation scripts instead.

## Tech constraints
- Python 3.11, PyTorch, Hugging Face Transformers + PEFT, scikit-learn,
  XGBoost or LightGBM, pyang/yangson for YANG validation.
- AWS: S3, SageMaker (Processing + Training), Step Functions, ECR, CloudWatch,
  AWS Budgets. Infrastructure as code with AWS CDK (Python).
- Backbone is a config value, not hard-coded. Check its license before use.
- Every run writes a manifest: git commit, recipe, data hashes, seed,
  instance type, wall-clock, cost estimate.
- Private S3 buckets only, encryption on, no public access, least-privilege IAM.

## Cost policy (user preference)
Use the cheapest pricing option whenever it does not change what is measured.
- Bedrock baselines: use Batch inference or the Flex service tier (both about
  50% below Standard) where the chosen model supports it, plus prompt caching
  for the shared few-shot prefix. Same model, same prompt, same decoding.
- Never pick a smaller or weaker baseline model, fewer few-shot examples,
  fewer seeds, or a smaller test set to save money. That weakens the comparison.
- Training: Spot with S3 checkpoints. Smoke-test on a tiny model before full runs.
- Right-size CPU instances; batch jobs only, no always-on endpoints.
- Latency for LLM baselines is measured on a small Standard-tier sample, since
  Flex and Batch add queueing delay that is not model latency.
- Cost reporting records the pricing tier actually used and also the
  Standard-tier equivalent, so cost comparisons in the paper are not skewed by
  discounts that a reader might not get.

## How to start (instructions for the agent)
1. Run `make ingest`. Read `data/raw/DATA_STATUS.md`.
2. Tell the user which datasets are NEEDS_MANUAL and the exact steps. Do not invent data.
3. Continue with every task that does not depend on missing data (Task A YANG data
   is available from public Git repositories).
4. Work `tasks.md` in order. STOP at task 6.6 and wait for approval before any GPU spend.
5. Phase 2 items in `tasks.md` are deferred; do not start them unprompted.
6. Report cost: never exceed the budget caps in the requirements.

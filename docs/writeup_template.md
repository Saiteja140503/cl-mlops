# Capstone Write-Up (2–3 Pages) — Continual-Learning MLOps Platform

> Fill in the bracketed `[OBSERVED: ...]` fields after running `scripts/drift_benchmark.py`, `scripts/ablation_experiments.py`, and Scenarios A–E locally, then export to PDF for submission.

## 1. Which drift layer was most useful, and which produced false alarms?
- **Most useful:** `[OBSERVED: e.g., L2 pooled YOLO backbone embeddings (domain AUC / MMD) + L1 brightness PSI]` — Layer 1 gives immediate human-readable root causes (`brightness PSI = ...`), while Layer 2 YOLO backbone features track shifts that actually impact detector mAP.
- **False alarms:** `[OBSERVED: record false-alarm rate from reports/drift_benchmark.json on W46 vs W47 vs W48 and which layer triggered before tuning configs/drift.yaml]`.

## 2. Did active learning beat random selection for the same labelling budget? By how much?
- **Experiment (`budget = 100` images from W49):**
  - Random selection `new_week` mAP50-95: `[OBSERVED from reports/ablation_summary.json]`
  - Active learning (`uncertainty + novelty + disagreement -> greedy k-center`) `new_week` mAP50-95: `[OBSERVED from reports/ablation_summary.json]`
  - **Delta & takeaway:** `[OBSERVED: +/- X.XX points — explain why k-center diversity + uncertainty helped or where noisy pre-annotations / small budget limited gains]`.

## 3. Where did reproducibility break, and how did you fix it?
- **MLflow 3 FileStore deprecation:** MLflow 3.18+ rejects local `./mlruns` file-store URIs by default (`MlflowException`), breaking local pipeline runs unless backed by a DB. Fixed by defaulting local tracking to `sqlite:///reports/mlflow.db` (and Postgres in Docker Compose).
- **Orchestrator bootstrap state:** Starting `reports/state.json` with `last_retrain_week = null` caused `weeks_between(None, week) == 999`, triggering a scheduled retrain on the quiet baseline week. Fixed by recording the `v1.0.0` bootstrap week in `state.json`.
- **GitHub Actions tag safeguard:** Registry tags pushed with `secrets.GITHUB_TOKEN` do not trigger `cd.yml`. Fixed via `REGISTRY_PUSH_TOKEN` plus a `workflow_dispatch` fallback (`ADR-003`).
- **Forgetting check (`T-10.4`):** Night-only (`replay=0.0`) golden mAP `[OBSERVED]` vs. night + 30% replay golden mAP `[OBSERVED]`.

## 4. What would you change before running this for a real client with 50 cameras?
- **Compute & cost:** Run Layer 1 image properties at the edge or on sampled frames; batch Layer 2 embeddings on GPU rather than CPU; cap experiment grids strictly with `budget.max_compute_hours_per_week` and prefer warm-start + LoRA/partial-freeze sweeps over full grids.
- **Labelling throughput:** Route only top-k diverse frames per camera site (`k-center` stratified by `camera_id`), enforce a 10% dual-reviewer overlap to monitor inter-annotator agreement, and use active-learning thresholds to avoid saturating annotators when all 50 cameras experience the same weather event.
- **Privacy & compliance:** Blur faces/license plates at ingestion before persisting the 5% + low-confidence sample to `s3://drops`, enforce S3 lifecycle retention (e.g., 30 days), and isolate customer buckets per tenant.
- **On-call load:** Deduplicate Prometheus alerts by site/model rather than per camera, require sustained windows (`for: 30m`) on `ConfidenceCollapse`/`NoDetections`, and automate 24-hour post-deploy rollback (`scripts/rollback_webhook.py`) so on-call only investigates escalated severe shifts (`action = escalate`).

## 5. What is the single biggest risk in this design?
- **Feedback / label poisoning and silent concept drift:** If faulty pre-annotations are rubber-stamped by reviewers in Label Studio (and oversampled `x2` in `build_dataset.py`), or if `P(y|x)` shifts faster than the 1–2% daily audit sample detects, the continual loop reinforces wrong labels while passing unlabelled Layer 1–3 checks. Mitigate with strict golden-set + per-slice regression gates, annotator overlap audits, and immutable `golden@v1` governance.

## Appendix: Evidence Screenshots
- `[Insert Grafana "Model Health" dashboard screenshot showing W46 -> W49 drift & EmbeddingDrift alert]`
- `[Insert MLflow parallel-coordinates & weekly-pipeline experiment history screenshot]`
- `[Insert gto show / GitHub Actions prod approval & rollback timestamps]`
- `[Insert clean gitleaks scan output]`

# Capstone Write-Up (2–3 Pages) — Continual-Learning MLOps Platform

> **Track A (Vision — Ultralytics YOLO26n on COCO128)** • **Production Champion:** `yolo-detector@v1.0.0#prod` (Golden mAP50-95: `0.4917`)

## 1. Which drift layer was most useful, and which produced false alarms?
- **Most useful:** **Layer 2 (YOLO backbone embedding MMD + Domain Classifier AUC)** paired with **Layer 1 (Image-property PSI)** — Layer 1 gives immediate human-readable root causes (`2026-W49`: `brightness PSI = 12.60`, `contrast PSI = 12.60`, `sharpness PSI = 4.50`; `2026-W51`: `brightness PSI = 6.16`, `contrast PSI = 6.14`), while Layer 2 YOLO backbone features track shifts that actually impact detector mAP (`2026-W49`: `embedding MMD p=0.0020`, `domain AUC = 0.95`; `2026-W51`: `embedding MMD p=0.0020`, `domain AUC = 0.75`), achieving **`harm_correlation = 0.774`** across the 18-point sensitivity grid in `reports/drift_benchmark.json`.
- **False alarms:** **`0.0%` false-alarm rate** in `reports/drift_benchmark.json` on clean baseline weeks (`2026-W46->2026-W47` and `2026-W47->2026-W48` both returned `l1_fired: false` and `action: skip`). Layer 1 pixel histograms are more sensitive to minor lighting/exposure jitter at small sample sizes, whereas gating retrains with Layer 2 YOLO embeddings + `mmd_p <= 0.01` prevented spurious retrains.

## 2. Did active learning beat random selection for the same labelling budget? By how much?
- **Experiment (`scripts/ablation_experiments.py --week 2026-W49 --next-week 2026-W50 --budget 50`):**
  - Random selection `new_week` (`2026-W50` test) mAP50-95: **`0.4365`** (`reports/ablation_summary.json`)
  - Active learning (`uncertainty + novelty + disagreement -> greedy k-center`) `new_week` (`2026-W50` test) mAP50-95: **`0.4695`** (`reports/ablation_summary.json`)
  - **Delta & takeaway:** **`+0.0330` mAP50-95** (`+3.30` points) for the same 50-image labelling budget. Greedy k-center diversity prevented the budget from collapsing onto redundant near-duplicate dark frames, while uncertainty/novelty prioritized hard objects under night shift.

## 3. Where did reproducibility break, and how did you fix it?
- **MLflow 3 FileStore deprecation:** MLflow 3.18+ rejects local `./mlruns` file-store URIs by default (`MlflowException`), breaking local pipeline runs unless backed by a DB. Fixed by defaulting local tracking to `sqlite:///reports/mlflow.db` (and Postgres + MinIO in Docker Compose at `http://127.0.0.1:5000`).
- **Orchestrator bootstrap state:** Starting `reports/state.json` with `last_retrain_week = null` caused `weeks_between(None, week) == 999`, triggering a scheduled retrain on the quiet baseline week. Fixed by recording the `v1.0.0` bootstrap week in `state.json`.
- **DVC Windows queue worker & `.gitignore`:** Windows Celery workers failed when `.venv\Scripts` was missing from `PATH` and exited between queued tasks; fixed with `_ensure_venv_on_path()` and `wait_for_queue()` auto-restart in `src/clmlops/pipeline/weekly.py`, and tightened `data/raw/weeks/.gitignore` to `/2026-W*/` so `.dvc` pointer files stay tracked in Git.
- **CPU memory & empty detections:** Lowered `train.batch: 8` in `params.yaml`, chunked `prediction_profile()` in `src/clmlops/drift/prediction_drift.py` (`chunk_size=16, batch=8`), and handled `conf: []` in `src/clmlops/feedback/review_queue.py` via `max(r.get("conf") or [0.0])`.
- **GitHub Actions tag safeguard:** Registry tags pushed with `secrets.GITHUB_TOKEN` do not trigger `cd.yml`. Fixed via `REGISTRY_PUSH_TOKEN` plus a `workflow_dispatch` fallback (`ADR-003`).
- **Forgetting check (`T-10.4`):** Night-only (`night_only`, no replay) golden mAP50-95 **`0.4686`** (Night `0.3921`) vs. `night_plus_replay` golden mAP50-95 **`0.4698`** (Night `0.3762`) — replay preserved golden-set performance while adapting to drifted data.

## 4. What would you change before running this for a real client with 50 cameras?
- **Compute & cost:** Run Layer 1 image properties at the edge or on sampled frames; batch Layer 2 embeddings on GPU rather than CPU; cap experiment grids strictly with `budget.max_compute_hours_per_week` and prefer warm-start + LoRA/partial-freeze sweeps over full grids.
- **Labelling throughput:** Route only top-k diverse frames per camera site (`k-center` stratified by `camera_id`), enforce a 10% dual-reviewer overlap to monitor inter-annotator agreement, and use active-learning thresholds to avoid saturating annotators when all 50 cameras experience the same weather event.
- **Privacy & compliance:** Blur faces/license plates at ingestion before persisting the 5% + low-confidence sample to `s3://drops`, enforce S3 lifecycle retention (e.g., 30 days), and isolate customer buckets per tenant.
- **On-call load:** Deduplicate Prometheus alerts by site/model rather than per camera, require sustained windows (`for: 30m`) on `ConfidenceCollapse`/`NoDetections`, and automate 24-hour post-deploy rollback (`scripts/rollback_webhook.py`) so on-call only investigates escalated severe shifts (`action = escalate`).

## 5. What is the single biggest risk in this design?
- **Feedback / label poisoning and silent concept drift:** If faulty pre-annotations are rubber-stamped by reviewers in Label Studio (and oversampled `x2` in `build_dataset.py`), or if `P(y|x)` shifts faster than the 1–2% daily audit sample detects, the continual loop reinforces wrong labels while passing unlabelled Layer 1–3 checks. Mitigate with strict golden-set + per-slice regression gates, annotator overlap audits, and immutable `golden@v1` governance.

## Appendix: Evidence Screenshots
- **Grafana Model Health (Tiers 1–3) & Prometheus Alerts (`EmbeddingDrift` Firing):**
  - ![Grafana Tier 1](assets/grafana_tier1_service.jpg)
  - ![Grafana Tier 2 (W49 Drift)](assets/grafana_tier2_input.jpg)
  - ![Grafana Tier 3](assets/grafana_tier3_output.jpg)
  - ![Prometheus Alerts](assets/prometheus_alerts.jpg)
- **MLflow Experiment & Ablation Runs:**
  - ![MLflow Runs](assets/mlflow_runs.jpg)
- **GTO Registry (`yolo-detector@v1.0.0#prod`), Git Log & Label Studio (50/50 Tasks):**
  - ![GTO & Git Log](assets/gto_git_log.png)
  - ![Label Studio Queue](assets/label_studio_queue.jpg)
- **Lint & Unit Tests (`ruff check src tests` clean, `20 passed` in `pytest`):**
  - ![Ruff & Pytest](assets/ruff_pytest.png)

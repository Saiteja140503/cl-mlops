# Capstone Write-Up — Continual-Learning MLOps Platform

> **Track A (Vision — Ultralytics YOLO26n on COCO128)**  
> **Champion in Production:** `yolo-detector@v1.0.0#prod` (Golden mAP50-95: `0.4917`)

---

## 1. Which drift layer was most useful, and which produced false alarms?

- **Most useful:** **Layer 2 (YOLO backbone embedding MMD + Domain Classifier AUC)** paired with **Layer 1 (Image-property PSI)** for root-cause explainability.
  - On `2026-W49` (severe night drift), Layer 2 immediately flagged `embedding MMD p=0.0020` and `domain AUC = 0.95 (severe)`, while Layer 1 explained *why* (`brightness PSI = 12.60`, `contrast PSI = 12.60`, `sharpness PSI = 4.50`, `saturation PSI = 0.39`).
  - On `2026-W51`, Layer 2 detected `embedding MMD p=0.0020`, `domain AUC = 0.75`, and Layer 1 reported `brightness PSI = 6.16`, `contrast PSI = 6.14`, `sharpness PSI = 1.63`.
  - Across the 18-point sensitivity grid in `reports/drift_benchmark.json`, drift severity correlated with detector mAP degradation at **`harm_correlation = 0.774`**.
- **False alarms:** **0.0% false-alarm rate** on clean baseline weeks (`2026-W46 -> 2026-W47` and `2026-W47 -> 2026-W48` both returned `l1_fired: false` and `action: skip`). Layer 1 pixel-histogram PSI is more sensitive to minor lighting/exposure jitter at small sample sizes, whereas Layer 2 YOLO embeddings + `mmd_p <= 0.01` prevented spurious retrains.

---

## 2. Did active learning beat random selection for the same labelling budget? By how much?

- **Experiment (`scripts/ablation_experiments.py --week 2026-W49 --next-week 2026-W50 --budget 50`):**
  - **Random selection** (`2026-W50` test mAP50-95): **`0.4365`**
  - **Active learning** (uncertainty + novelty + greedy k-center diversity, `2026-W50` test mAP50-95): **`0.4695`**
  - **Delta & takeaway:** **`+0.0330` mAP50-95** improvement for the exact same 50-image labelling budget. Greedy k-center diversity prevented the budget from collapsing onto redundant near-duplicate dark frames, while uncertainty/novelty prioritized hard objects under night shift.

---

## 3. Where did reproducibility break, and how did you fix it?

1. **MLflow 3.18+ FileStore deprecation:** MLflow 3.18+ rejects local `file://` tracking URIs (`MlflowException`). Fixed by routing local tracking to `sqlite:///reports/mlflow.db` and Docker tracking to `http://127.0.0.1:5000` (PostgreSQL + MinIO).
2. **DVC Windows queue workers & `.gitignore`:**
   - Windows Celery workers failed when `.venv\Scripts` was not on `PATH` and exited between queued tasks; fixed by adding `wait_for_queue()` worker auto-restart in `src/clmlops/pipeline/weekly.py`.
   - `data/raw/weeks/.gitignore` previously ignored `*.dvc` files; fixed with a trailing slash (`/2026-W*/`) so `.dvc` pointer files stay tracked in Git.
3. **CPU Memory (`DefaultCPUAllocator`) under `2026-W51` & ablations:** Inference/training at `batch=16` on all images at once hit CPU memory limits. Fixed by setting `train.batch: 8` in `params.yaml` and chunking `prediction_profile` in `src/clmlops/drift/prediction_drift.py` (`chunk_size=16, batch=8`).
4. **Empty detection records in Active Learning:** Images with `0` predicted boxes had `conf: []`, causing `max([])` to raise `ValueError` in `src/clmlops/feedback/review_queue.py`. Fixed with `max(r.get("conf") or [0.0])`.
5. **Forgetting check (`night_only` vs `night_plus_replay`):**
   - `night_only` (no replay): Golden mAP50-95 = **`0.4686`** (Night = `0.3921`)
   - `night_plus_replay`: Golden mAP50-95 = **`0.4698`** (Night = `0.3762`) — replay preserved golden-set performance while adapting to drifted data.

---

## 4. What would you change before running this for a real client with 50 cameras?

- **Compute & cost:** Compute Layer 1 image stats at the edge on sampled frames; run Layer 2 embeddings and YOLO training on GPU rather than CPU; enforce `budget.max_compute_hours_per_week` and use warm-start + partial-freeze sweeps instead of full 8-run grids.
- **Labelling throughput:** Stratify greedy k-center selection by `camera_id` so one broken/foggy camera cannot consume all 50–100 weekly review slots, and require 10% dual-annotator overlap to measure label agreement.
- **Privacy & compliance:** Blur faces and license plates before persisting sampled frames to `s3://drops`, set 30-day S3 lifecycle expiration, and isolate buckets per tenant.
- **On-call load:** Deduplicate Prometheus alerts by site/model rather than per camera, require sustained alert windows, and keep automated rollback (`gto assign ... --stage prod`) one command away so on-call only investigates `escalate` events.

---

## 5. What is the single biggest risk in this design?

- **Feedback / label poisoning & silent concept drift:** If faulty pre-annotations are rubber-stamped in Label Studio (and oversampled in `build_dataset.py`), or if ground-truth class semantics shift faster than delayed human audits catch, the continual loop can reinforce wrong labels while passing unlabelled Layer 1–3 checks.
- **Mitigation:** Immutable `golden` regression gate, per-slice gates (`night`, `small_objects`), 7-gate promotion policy (which safely rejected `2026-W49` and `2026-W51` challengers on `new_week_gain` and `latency_p95`), and instant GTO rollback (`v1.0.0#prod`).

---

## Appendix: Evidence Screenshots

| Tier 1: Service Health | Tier 2: Input Health (W49 Drift) |
|---|---|
| ![Grafana Tier 1](assets/grafana_tier1_service.jpg) | ![Grafana Tier 2](assets/grafana_tier2_input.jpg) |

| Tier 3: Output Health | Prometheus Drilldown & Alerts |
|---|---|
| ![Grafana Tier 3](assets/grafana_tier3_output.jpg) | ![Grafana Drilldown](assets/grafana_metrics_drilldown.jpg) |

| GTO Registry & Pipeline Commits | Lint & Unit Tests (`ruff` + `pytest`) |
|---|---|
| ![GTO & Git Log](assets/gto_git_log.png) | ![Ruff & Pytest](assets/ruff_pytest.png) |

| MLflow Experiment & Ablation Runs | Label Studio Review Queue (50/50 Tasks) |
|---|---|
| ![MLflow Runs](assets/mlflow_runs.jpg) | ![Label Studio](assets/label_studio_queue.jpg) |

| Prometheus Alerts (`EmbeddingDrift` Firing) |
|---|
| ![Prometheus Alerts](assets/prometheus_alerts.jpg) |

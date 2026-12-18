# Continual-Learning MLOps Platform (`cl-mlops`)

An end-to-end continual-learning MLOps platform for a **YOLO object detector** (Track A, required) and an optional **DPO-aligned instruction LLM** (Track B), built around **DVC + GTO**, **MLflow 3**, **Evidently 0.7**, **GitHub Actions**, **FastAPI + ONNX**, **Prometheus + Grafana**, and **Label Studio**.

---

## 1. Quickstart (Local Platform)

### Prerequisites
- Python `>= 3.11`
- Git, Docker & Docker Compose
- ~20 GB free disk space (GPU optional; all demos run on CPU with `yolo26n.pt` / `yolo11n.pt`)

### Setup
```bash
cp .env.example .env
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"

# On a fresh clone, Git & DVC are already initialized; configure local MinIO creds & pull data:
dvc remote modify --local minio access_key_id minioadmin
dvc remote modify --local minio secret_access_key minioadmin
yolo settings mlflow=False
# dvc pull   # optional: fetch DVC-tracked data & champion weights from MinIO

# Start local platform (MinIO, Postgres, MLflow, Prometheus, Pushgateway, Grafana, Label Studio)
make up
make healthcheck
python scripts/log_dummy_mlflow.py
```

### Services & Ports
| Service | URL |
| :--- | :--- |
| MinIO Console | `http://localhost:9001` |
| MLflow UI | `http://localhost:5000` |
| Grafana | `http://localhost:3000` |
| Prometheus | `http://localhost:9090` |
| Pushgateway | `http://localhost:9091` |
| Label Studio | `http://localhost:8080` |
| Detector API | `http://localhost:8000` |

---

## 2. Simulating Weekly Data & Running Tests

```bash
# Run lint + unit/contract tests
make lint
make test

# Simulate 6 weeks (W46-W51) with night drift starting in week 4 (W49)
# Automatically carves out data/golden/ first
python -m clmlops.data.simulate_weeks --src data/base --weeks 6 --start-week 46 --drift-from 3 --drift night --per-week 300

# Create golden, night, and small-object (<32x32 px) slice YAMLs
python scripts/create_slices.py
```

---

## 3. Reproducing the 5 Capstone Scenarios (Module 12)

> **Bootstrap (`v1.0.0`):** Train on `2026-W46` (`python -m clmlops.data.build_dataset --week 2026-W46 && python -m clmlops.train.train_yolo`), register `yolo-detector@v1.0.0`, and assign `#prod` via `gto`.

1. **Scenario A — Quiet week (no drift, no retrain):**
   ```bash
   python -m clmlops.pipeline.weekly --week 2026-W47
   ```
   Expected: validation passes, drift severity `none`, action `skip`, champion unchanged (`v1.0.0`).

2. **Scenario B — Night drift -> retrain, promote, deploy:**
   ```bash
   python -m clmlops.pipeline.weekly --week 2026-W49
   ```
   Expected: brightness PSI & domain AUC fire -> 8-run DVC queue -> challenger beats champion on `new_week` & passes golden/bootstrap gates -> `yolo-detector@v1.1.0#staging` -> CD shadow deploy -> approval -> `#prod` canary -> `100%`.

3. **Scenario C — Challenger rejected:**
   Override `data.replay_ratio=0` or `epochs=1` so the challenger forgets daytime golden data -> `golden_regression` gate FAILS -> nothing registered.

4. **Scenario D — Production degradation & rollback (< 5 min):**
   Replay bad traffic (`python scripts/replay.py --week-dir data/raw/weeks/2026-W49 --rps 5`) -> Prometheus `ConfidenceCollapse` / `NoDetections` fires -> `gto assign yolo-detector --version v1.1.0 --stage prod && git push origin --tags` (or `scripts/rollback_webhook.py`).

5. **Scenario E — Feedback loop closes:**
   Push 100 active-learning tasks (`clmlops.feedback.review_queue.push_review_batch("2026-W49", budget=100)`), export corrections to `data/feedback/2026-W49/`, and run `--week 2026-W50`. Verify `n_feedback` in `data/processed/manifest.json` and MLflow.

---

## 4. Architecture, Decisions & Write-Up
- Architecture & failure modes: [docs/architecture.md](docs/architecture.md)
- Decision log (ADRs): [docs/decisions.md](docs/decisions.md)
- Capstone write-up & observed results: [docs/capstone_writeup.md](docs/capstone_writeup.md) | [docs/submission_report.html](docs/submission_report.html)
- Drift benchmark & ablations:
  ```bash
  python scripts/drift_benchmark.py --embedder yolo
  python scripts/ablation_experiments.py --week 2026-W49 --next-week 2026-W50 --budget 50
  ```

# System Architecture — Continual-Learning MLOps Platform

## 1. Overview & Architecture Diagram (T-1.1)

This platform implements an evidence-driven continual-learning loop (Google MLOps Maturity Level 2) for a **YOLO object detector** (Track A, required) with an optional **DPO-aligned instruction LLM** (Track B).

**Architectural Customization (T-1.1):** Compared to the baseline guide diagram, we replace the bare FastAPI direct deployment with an **ONNX Runtime + Nginx weighted-canary gateway** in front of `detector` (champion) and `detector-canary` (staging shadow / production canary). This provides:
- Deterministic low-latency CPU inference via ONNX export verification (`clmlops.serve.export`),
- Zero-downtime 10% -> 100% canary traffic shifting via Nginx upstream weights in Docker Compose,
- Clean decoupling between shadow evaluation (staging) and live traffic splitting (production).

```mermaid
flowchart TB
    subgraph DATA["DATA PLANE"]
        DROP["Weekly Drop Zone<br/>MinIO s3://drops/YYYY-Www"] --> VAL["Validation Gate<br/>schema, corrupt, leakage, size, 10x class-mix"]
        VAL --> DRIFT["Drift Service<br/>L1 Props · L2 YOLO/CLIP MMD+AUC · L3 Preds"]
        DRIFT --> POLICY["Decision Policy<br/>skip | request_labels | retrain | escalate"]
    end

    subgraph TRAIN["TRAIN PLANE"]
        REG["Data Registry<br/>DVC + GTO tags (weekly-data, train-set)"]
        BUILDER["Dataset Builder<br/>new + feedback (x2) + replay (30%)"]
        QUEUE["Experiment Queue<br/>dvc exp run --queue (budget-capped)"]
        MLFLOW["MLflow Tracking<br/>Postgres + MinIO (lineage tags & curves)"]
        REG --> BUILDER --> QUEUE --> MLFLOW
    end

    subgraph RELEASE["RELEASE PLANE"]
        EVAL["Evaluator<br/>Golden + New-Week + Night/Small Slices + Bootstrap CI"]
        MREG["Model Registry<br/>DVC + GTO (yolo-detector@vX.Y.Z, #staging/#prod)"]
        CD["CD Pipeline<br/>GitHub Actions on GTO tag -> ONNX + Contract Tests"]
        SERVE["Serving Gateway<br/>Nginx Canary + FastAPI/ONNX (Champion + Shadow)"]
        EVAL --> MREG --> CD --> SERVE
    end

    subgraph OPERATE["OPERATE PLANE"]
        MON["Monitoring & Alerts<br/>Prometheus + Pushgateway + Grafana (4 tiers) + Auto-Rollback"]
        PLOG["Prediction Log & Sampled Inputs<br/>JSONL + s3://drops"]
        AL["Active Learning<br/>uncertainty + novelty + disagreement -> k-center"]
        HITL["Review & Preferences<br/>Label Studio (Vision) / A-B Store (LLM)"]
        SERVE --> PLOG --> MON
        PLOG --> AL --> HITL
    end

    POLICY -- "retrain / escalate" --> BUILDER
    POLICY -- "request_labels" --> AL
    MLFLOW -- "best challenger" --> EVAL
    HITL -- "feedback -> next week" --> REG
```

---

## 2. Chosen Use Case & Drift Examples (T-1.2)

**Use Case:** **Warehouse Safety & Operations Camera** (detecting `person`, `forklift`, `pallet`, `helmet`, `box` on loading bays and aisles).

| Drift Type | Formal View | Concrete Warehouse Examples |
| :--- | :--- | :--- |
| **Covariate (Data) Drift** | $P(x)$ changes, $P(y \mid x)$ stays | 1. **Night-shift / dim lighting:** Loading bay doors close or overhead LEDs fail, dropping brightness and increasing sensor noise.<br>2. **New camera hardware / fog:** Condensation or a higher-resolution wide-angle camera changes sharpness, aspect ratio, and lens blur. |
| **Prior (Label) Drift** | $P(y)$ changes | 1. **Peak shipping shift:** Forklift-to-person ratio jumps 4x during overnight freight loading.<br>2. **Seasonal inventory surge:** Small cardboard `box` detections dominate while `pallet` counts drop. |
| **Concept Drift** | $P(y \mid x)$ changes | 1. **PPE uniform change:** Warehouse switches staff high-vis vests from neon yellow to dark blue; old visual cues for `staff`/`person` shift.<br>2. **Re-labelling policy:** Operations redefines stacked shrink-wrapped boxes as a single `pallet` rather than individual `box` annotations. |

*Terminology note:* Vision uses **human-in-the-loop (HITL) + active learning** (supervised bounding-box corrections), whereas Track B LLM uses **preference learning / RLHF via DPO**.

---

## 3. Failure-Mode Table (T-1.3)

| Step | Failure Scenario | Behaviour | How It Is Detected | Who Is Alerted |
| :--- | :--- | :--- | :--- | :--- |
| **1. Ingest** | Missing week folder in `s3://drops` or MinIO unreachable | Stop immediately; log `action = no_data`; keep champion untouched | `aws s3 sync` / `ingest.py` non-zero exit or empty directory check | Data owner |
| **2. Validate** | Corrupt image, golden-set leakage, bad YOLO bbox, or >10x class jump | Hard gate: stop before drift; keep raw drop versioned for inspection | `validate.py` exits 1 and writes `reports/validation_<week>.json` | Data owner |
| **3. Detect Drift** | Embedding model load failure or reference window missing | Stop loop; no retrain triggered; log step error | Exception in `image_drift.py` / `dvc repro drift` failure | ML on-call |
| **4. Decide** | Missing `manifest.json` or invalid `drift.yaml` threshold config | Stop loop safely; default to no retrain | Schema/key error in `policy.py` | ML on-call |
| **5. Build Train Set** | Empty training pool or accidental `test/` leakage | Abort training stage before fitting | `build_dataset.py` assertion on pool size and path exclusion | ML on-call |
| **6. Experiment Grid** | One experiment crashes (OOM) vs. all fail; or budget exceeded | Single crash: continue others & pick from finished; all fail / budget hit: stop | `dvc queue status` + MLflow run status + compute budget tracker | ML on-call |
| **7. Select (Evaluate)** | Challenger fails golden-regression or latency gate | Normal outcome: reject challenger, retain champion, log failed gates | `compare.py` outputs `promote: false` in `reports/promotion_<week>.json` | Team channel (info) |
| **8. Register & Promote** | `gto register` or `git push --tags` fails (auth/network) | Stop; without a pushed GTO tag, CD never triggers so production stays safe | Non-zero exit in `promote.py` | ML on-call |
| **9. Deploy (CD)** | Contract test fails or Docker build/healthcheck fails | Abort deploy; existing champion containers remain serving traffic | `pytest tests/contract` failure or `curl /info` non-200 in `deploy.sh` | ML on-call |
| **10. Monitor & Feedback** | `ConfidenceCollapse`, `NoDetections`, or `LabelledMapDrop` fires | Trigger Alertmanager webhook -> automatic rollback to previous `prod` tag | Prometheus alert rules + Grafana panels | ML on-call & Data owner |

---

## 4. Non-Functional Requirements (M1.6)

| Requirement | Target | How Verified |
| :--- | :--- | :--- |
| **Detection Latency (p95, CPU, 640 px, nano)** | `< 150 ms` | Measured in `evaluate.py:latency_ms()` and `tests/contract` |
| **Weekly Pipeline Wall Time (CPU demo scale)** | `< 2 hours` (capped at `4.0 h` budget) | Enforced by `budget.max_compute_hours_per_week` in `weekly.py` |
| **Time from Approval to Production** | `< 15 minutes` | Automated CD workflow (`cd.yml`) + `deploy.sh` canary rollout |
| **Rollback Time** | `< 5 minutes` | Single GTO tag assignment (`gto assign ... --stage prod`) or webhook |
| **Reproducibility** | `100%` rebuildable from Git tag | `dvc.lock` + `params.yaml` + MLflow `git_sha` & `data_version` tags |
| **Golden-Set Regression Allowed** | `<= 1.0 mAP50-95 point` (`0.010`) | Hard promotion gate in `configs/promotion.yaml` |

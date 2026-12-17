# Architecture Decision Records (ADRs)

---

## ADR-001: Source of Truth Split Between DVC + GTO and MLflow

- **Context:** Both DVC (+ GTO) and MLflow provide model registries. Running two independent registries without clear ownership creates split-brain state where a model version in MLflow disagrees with the deployed Git state.
- **Decision:** **DVC + GTO is the single source of truth** for dataset versions (`weekly-data@vYYYY.WW.P`, `train-set@vYYYY.WW.P`) and model versions/stages (`yolo-detector@vX.Y.Z`, `#staging`, `#prod`). **MLflow is the experiment notebook** (metrics, curves, artifacts, lineage tags), and MLflow registered model aliases (`@champion`, `@challenger`) are updated as a **read-only mirror** by the CD pipeline (`clmlops.registry.mlflow_mirror`).
- **Alternatives Considered:**
  1. Using MLflow Model Registry as the source of truth and polling it for CD. Rejected because Git tags natively trigger GitHub Actions and bind model stages directly to exact `dvc.lock` and `params.yaml` commits.
  2. Using DVC without MLflow. Rejected because DVC's CLI lacks rich interactive epoch curves, confusion matrices, and parallel-coordinates visualizations.
- **Consequences:** Every MLflow run must carry `git_sha`, `data_version`, `week`, and `dvc_exp_name` lineage tags. Engineers never promote models manually in the MLflow UI.

---

## ADR-002: Python Orchestrator (`weekly.py`) Triggered by GitHub Actions Cron

- **Context:** A DVC pipeline (`dvc.yaml`) is a static DAG and cannot express conditional branching ("stop here if drift is `none`, route to Label Studio if `request_labels`, otherwise queue an 8-run experiment grid").
- **Decision:** Keep the decision and control flow in a testable, idempotent Python orchestrator (`src/clmlops/pipeline/weekly.py`) invoked by GitHub Actions (`continual-training.yml`) on a weekly cron (`30 1 * * 1`) or `workflow_dispatch`, calling `dvc repro validate drift` and conditionally queuing experiments.
- **Alternatives Considered:**
  1. Airflow or Prefect from day one. Rejected for the core setup to minimize infrastructure moving parts; steps are modularized as pure Python functions so porting to Prefect/Airflow is trivial.
  2. Bash scripts inside GitHub Actions YAML. Rejected because YAML bash logic cannot be unit-tested cleanly.
- **Consequences:** Orchestration logic is unit- and integration-testable locally via `pytest`. State idempotency is tracked in `reports/state.json` and logged to the `weekly-pipeline` MLflow experiment.

---

## ADR-003: Solving the GitHub Actions Tag-Triggering Safeguard (T-8.5)

- **Context:** GitHub Actions blocks recursive workflow triggers: tags pushed using the default `secrets.GITHUB_TOKEN` will **not** trigger `cd.yml` (`on: push: tags: ["*#*"]`).
- **Decision:** Support a fine-grained Personal Access Token / GitHub App token stored in `secrets.REGISTRY_PUSH_TOKEN` for pushing GTO tags in `continual-training.yml`, with an explicit `workflow_dispatch` fallback on `cd.yml` (`inputs.tag`) if `REGISTRY_PUSH_TOKEN` is absent.
- **Alternatives Considered:**
  1. Merging CT and CD into a single monolithic workflow. Rejected because it breaks separation of concerns and prevents manual/rollback tag pushes from triggering the same CD pipeline.
  2. External webhook relay. Rejected as unnecessary operational complexity.
- **Consequences:** Both automated weekly promotions and manual `gto assign ... --stage prod` rollbacks invoke the exact same `cd.yml` deployment path, while `prod` remains gated by GitHub Environment required reviewers.

---

## ADR-004: Serving & Safe Rollout Strategy (ONNX + Nginx Shadow/Canary)

- **Context:** Deploying a newly promoted model directly to 100% of production traffic risks silent regressions or latency spikes.
- **Decision:** Export models to ONNX (`clmlops.serve.export`) and verify I/O contract tests before building the Docker image. Use **shadow mode** inside the FastAPI serving app (`SHADOW_PATH`) for `#staging`, and **10% -> 100% weighted Nginx canary** via `deploy/deploy.sh` for `#prod`. Rollback re-assigns `#prod` to the previous GTO version manually or via Alertmanager webhook (`scripts/rollback_webhook.py`).
- **Alternatives Considered:**
  1. Kubernetes + Argo Rollouts / KServe. Better for multi-node cloud clusters, but overkill for a single-host Docker Compose evaluation environment.
  2. Direct in-place container swap without canary. Rejected due to lack of blast-radius containment.
- **Consequences:** FastAPI exposes `/info`, `/predict`, and `/metrics` including rolling champion/shadow `shadow_agreement` (IoU-matched F1), enabling sub-5-minute rollbacks.

---

## ADR-005: Pooled YOLO Backbone Features vs. CLIP for Layer-2 Embedding Drift

- **Context:** Module 4 requires comparing generic CLIP embeddings against task-specific pooled YOLO backbone features for Layer-2 drift detection (MMD + domain-classifier AUC).
- **Decision:** Implement both `CLIPImageEmbedder` and `YoloBackboneEmbedder` behind a common `embed(paths)` interface in `src/clmlops/drift/embeddings.py`, defaulting to **YOLO backbone embeddings** when champion weights exist (with CLIP fallback) and caching per-week `.npy` vectors under `data/cache/`.
- **Alternatives Considered:**
  1. CLIP-only embeddings. CLIP captures broad semantic shifts well, but can trigger false alarms on background changes the detector ignores, or miss subtle small-object degradations.
  2. Pixel histograms only. Misses semantic and structural covariate shifts.
- **Consequences:** Drift scores align closely with actual detector mAP drops while remaining fast to compute on CPU via cached embeddings and 64-D PCA reduction.

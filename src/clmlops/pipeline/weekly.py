"""Idempotent, budget-aware weekly continual-learning orchestrator (Modules 8 & 11)."""

from __future__ import annotations

import argparse
import datetime
import itertools
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import mlflow
import yaml

from clmlops.data.build_dataset import _default_class_names, ensure_week_test_split
from clmlops.drift.policy import decide
from clmlops.evaluate.compare import apply_gates, format_markdown_summary
from clmlops.evaluate.evaluate import champion_vs_challenger
from clmlops.evaluate.model_card import generate_model_card
from clmlops.feedback.review_queue import push_review_batch
from clmlops.notify import notify
from clmlops.registry.promote import next_version, register_and_stage
from clmlops.train.select_best import best_experiment, total_compute_hours

STATE = Path("reports/state.json")


def _ensure_venv_on_path() -> None:
    """Ensure the active Python environment's Scripts/bin dir is on PATH and load .env."""
    bin_dir = str(Path(sys.executable).resolve().parent)
    cur_path = os.environ.get("PATH", "")
    if bin_dir.lower() not in cur_path.lower().split(os.pathsep):
        os.environ["PATH"] = bin_dir + os.pathsep + cur_path
    try:
        from dotenv import load_dotenv

        load_dotenv(override=False)
    except ImportError:
        pass


_ensure_venv_on_path()


def sh(*cmd: str) -> None:
    """Run a shell command with logging."""
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def iso_week() -> str:
    """Return current ISO year-week string (YYYY-Www)."""
    y, w, _ = datetime.date.today().isocalendar()
    return f"{y}-W{w:02d}"


def set_week(week: str, params_path: Path = Path("params.yaml")) -> None:
    """Update week in params.yaml for DVC reproducibility."""
    p = yaml.safe_load(params_path.read_text())
    p["week"] = week
    params_path.write_text(yaml.safe_dump(p, sort_keys=False))


def load_state(state_path: Path = STATE) -> dict:
    """Load orchestrator state JSON."""
    if state_path.exists():
        return json.loads(state_path.read_text(encoding="utf-8-sig"))
    return {"last_retrain_week": None, "done": []}


def save_state(state: dict, state_path: Path = STATE) -> None:
    """Persist orchestrator state JSON."""
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps(state, indent=2))


def weeks_between(a: str | None, b: str) -> int:
    """Compute whole weeks between two YYYY-Www strings."""
    if a is None:
        return 999
    da = datetime.date.fromisocalendar(int(a[:4]), int(a[6:]), 1)
    db = datetime.date.fromisocalendar(int(b[:4]), int(b[6:]), 1)
    return (db - da).days // 7


def wait_for_queue(timeout_h: float = 5.0, poll_sec: int = 10) -> None:
    """Poll `dvc queue status` until no queued/running tasks remain or raise TimeoutError."""
    deadline = time.monotonic() + timeout_h * 3600.0
    while time.monotonic() < deadline:
        proc = subprocess.run(
            ["dvc", "queue", "status"], check=False, text=True, capture_output=True
        )
        out = (proc.stdout or "") + (proc.stderr or "")
        queued = [ln for ln in out.splitlines() if "Queued" in ln]
        running = [ln for ln in out.splitlines() if "Running" in ln]
        if not queued and not running:
            return
        if queued and not running and "0 active, 0 idle" in out:
            subprocess.run(["dvc", "queue", "start", "--jobs", "1"], check=False)
        time.sleep(poll_sec)
    raise TimeoutError(f"DVC experiment queue did not finish within {timeout_h} hours")


def _ingest_week(week: str, dry_run: bool) -> bool:
    """Ingest from local weeks dir or S3 drop zone; return False if no data exists."""
    week_dir = Path(f"data/raw/weeks/{week}")
    if not (week_dir / "images").exists() or not any((week_dir / "images").iterdir()):
        ep = os.environ.get("S3_ENDPOINT", "http://localhost:9000")
        try:
            sh("aws", "s3", "sync", f"s3://drops/{week}", str(week_dir), "--endpoint-url", ep)
        except Exception:
            return False
    if not (week_dir / "images").exists() or not any((week_dir / "images").iterdir()):
        return False
    if not dry_run and Path(".dvc").exists():
        sh("dvc", "add", str(week_dir))
    return True


def run(week: str, dry_run: bool = False, state_path: Path = STATE) -> dict:
    """Execute the full weekly continual-learning loop idempotently."""
    state = load_state(state_path)
    if week in state["done"]:
        return {"week": week, "action": "already_done"}

    summary: dict = {"week": week, "dry_run": dry_run, "steps": []}
    log = lambda step, **kw: summary["steps"].append({"step": step, **kw})  # noqa: E731
    set_week(week)

    # 1. Ingest
    if not _ingest_week(week, dry_run=dry_run):
        summary["action"] = "no_data"
        log("ingest", ok=False)
        notify(f"[{week}] no data found for week; stopping.", level="warning")
        Path("reports").mkdir(exist_ok=True)
        Path(f"reports/weekly_{week}.json").write_text(json.dumps(summary, indent=2))
        return summary
    log("ingest", ok=True)

    # 2-3. Validate (hard gate) first, then detect drift
    try:
        sh("dvc", "repro", "validate")
        sh("dvc", "repro", "drift")
    except subprocess.CalledProcessError as exc:
        summary["action"] = "validation_or_drift_failed"
        log("validate_drift", ok=False, returncode=exc.returncode)
        notify(f"[{week}] pipeline halted at validate/drift (exit {exc.returncode}).", level="error")
        Path("reports").mkdir(exist_ok=True)
        Path(f"reports/weekly_{week}.json").write_text(json.dumps(summary, indent=2))
        raise

    drift = json.loads(Path(f"reports/drift_{week}.json").read_text())
    manifest_path = Path(f"data/raw/weeks/{week}/manifest.json")
    n_lab = json.loads(manifest_path.read_text()).get("n_labelled", 0) if manifest_path.exists() else 0

    # 4. Decide
    cfg = yaml.safe_load(Path("configs/drift.yaml").read_text())
    d = decide(drift, cfg, n_lab, weeks_between(state.get("last_retrain_week"), week))
    log("decide", severity=d.severity, action=d.action, reasons=d.reasons)
    summary["action"] = d.action

    if d.action == "request_labels":
        push_review_batch(week, budget=200)
        notify(f"[{week}] drift={d.severity}: 200 images sent for labelling. {d.reasons}")

    elif d.action in ("retrain", "escalate"):
        params = yaml.safe_load(Path("params.yaml").read_text())
        budget_h = float(params.get("budget", {}).get("max_compute_hours_per_week", 4.0))
        spent_h = total_compute_hours(week)
        if spent_h >= budget_h:
            summary["action"] = "budget_exceeded"
            log("budget", ok=False, spent_hours=spent_h, limit_hours=budget_h)
            notify(f"[{week}] compute budget exceeded ({spent_h:.2f}h >= {budget_h:.2f}h).", level="warning")
        else:
            # Ensure held-out 20% week test slice exists before queuing so both
            # temp worktrees and champion_vs_challenger share the identical split.
            data_cfg = params.get("data", {})
            names = _default_class_names(int(data_cfg.get("n_classes", 80)), data_cfg.get("class_names"))
            ensure_week_test_split(
                Path(f"data/raw/weeks/{week}"),
                names=names,
                test_fraction=0.2,
                seed=int(data_cfg.get("seed", 42)),
            )

            # 5-6. Pull champion for warm start and run experiment grid
            try:
                sh(
                    "dvc",
                    "artifacts",
                    "get",
                    os.environ.get("REPO_URL", "."),
                    "yolo-detector",
                    "--stage",
                    "prod",
                    "-o",
                    "models/champion/best.pt",
                    "--force",
                )
            except subprocess.CalledProcessError:
                pass  # initial bootstrap may not have a #prod artifact yet

            copy_args: list[str] = ["--copy-paths", f"data/raw/weeks/{week}"]
            if Path("models/champion/best.pt").exists():
                copy_args.extend(["--copy-paths", "models/champion"])
            if Path("data/cache").exists():
                copy_args.extend(["--copy-paths", "data/cache"])

            for init_m, lr0, replay in itertools.product(
                ("champion", "pretrained"), (0.001, 0.005), (0.2, 0.4)
            ):
                for attempt in range(3):
                    try:
                        sh(
                            "dvc",
                            "exp",
                            "run",
                            "--queue",
                            *copy_args,
                            "-S",
                            f"train.init={init_m}",
                            "-S",
                            f"train.lr0={lr0}",
                            "-S",
                            f"data.replay_ratio={replay}",
                        )
                        break
                    except subprocess.CalledProcessError:
                        if attempt == 2:
                            raise
                        time.sleep(1.0)
            sh("dvc", "queue", "start", "--jobs", "1")
            wait_for_queue(timeout_h=5.0)
            best = best_experiment(week)
            if best["dvc_exp"] and best["dvc_exp"] != "workspace":
                sh("dvc", "exp", "apply", best["dvc_exp"])
            log("train", best=best)

            # 7. Champion vs challenger evaluation
            champ_weights = (
                "models/champion/best.pt"
                if Path("models/champion/best.pt").exists()
                else "models/yolo-detector/best.pt"
            )
            sets = {
                "golden": "data/golden/dataset.yaml",
                "new_week": f"data/raw/weeks/{week}/test.yaml",
                "night": "data/slices/night.yaml",
                "small_objects": "data/slices/small_objects.yaml",
            }
            rep = champion_vs_challenger(
                champ_weights,
                "models/yolo-detector/best.pt",
                sets=sets,
                imgsz=int(params["train"]["imgsz"]),
                device=os.environ.get("DEVICE", str(params["train"]["device"])),
                latency_imgs=sorted(map(str, Path("data/golden/images").glob("*.jpg")))[:50],
            )
            gates = apply_gates(rep, yaml.safe_load(Path("configs/promotion.yaml").read_text()))
            rp = Path(f"reports/promotion_{week}.json")
            rp.write_text(json.dumps({"report": rep, "gates": gates}, indent=2))
            Path(f"reports/promotion_{week}.md").write_text(format_markdown_summary(week, rep, gates))
            log(
                "evaluate",
                promote=gates["promote"],
                failed=[c for c in gates["checks"] if not c["pass"]],
            )

            # 8. Register & stage (skip push on --dry-run)
            if gates["promote"]:
                proc_manifest = (
                    json.loads(Path("data/processed/manifest.json").read_text())
                    if Path("data/processed/manifest.json").exists()
                    else {}
                )
                if dry_run:
                    log("register", version="dry-run", stage="skipped")
                    notify(f"[{week}] --dry-run: challenger passed all gates; registration skipped.")
                else:
                    try:
                        target_ver = next_version("yolo-detector")
                    except Exception:
                        target_ver = "v1.0.0"
                    mc_path = generate_model_card(
                        version=target_ver,
                        week=week,
                        manifest=proc_manifest,
                        drift_report=drift,
                        eval_report=rep,
                        gate_result=gates,
                        mlflow_run_id=best["run_id"],
                    )
                    v = register_and_stage("yolo-detector", week, gates, rp, model_card_path=mc_path)
                    state["last_retrain_week"] = week
                    log("register", version=v, stage="staging")
                    notify(f"[{week}] {v} promoted to staging. Approve prod in GitHub.")
            else:
                failed_gates = [c["gate"] for c in gates["checks"] if not c["pass"]]
                notify(f"[{week}] challenger rejected: {failed_gates}")

        if d.action == "escalate":
            notify(f"[{week}] SEVERE drift, human review required: {d.reasons}", level="warning")
    else:
        notify(f"[{week}] no significant drift; champion retained.")

    if not dry_run:
        state["done"].append(week)
        save_state(state, state_path)

    Path("reports").mkdir(exist_ok=True)
    weekly_report = Path(f"reports/weekly_{week}.json")
    weekly_report.write_text(json.dumps(summary, indent=2, default=str))

    if not os.environ.get("MLFLOW_TRACKING_URI"):
        mlflow.set_tracking_uri("sqlite:///reports/mlflow.db")
    exp = mlflow.set_experiment("weekly-pipeline")
    with mlflow.start_run(run_name=f"pipeline/{week}", experiment_id=exp.experiment_id):
        mlflow.set_tags({"week": week, "action": summary["action"], "dry_run": str(dry_run)})
        mlflow.log_artifact(str(weekly_report))

    if not dry_run and Path(".git").exists():
        dvc_ptr = Path(f"data/raw/weeks/{week}.dvc")
        to_add = ["reports", "params.yaml"] + ([str(dvc_ptr)] if dvc_ptr.exists() else [])
        sh("git", "add", *to_add)
        sh("git", "commit", "-m", f"pipeline: {week} -> {summary['action']}", "--allow-empty")
        sh("dvc", "push")
        has_origin = (
            subprocess.run(["git", "remote", "get-url", "origin"], capture_output=True).returncode == 0
        )
        if has_origin:
            sh("git", "push")

    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the weekly continual-learning orchestrator.")
    parser.add_argument("--week", default="")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    res = run(args.week or iso_week(), dry_run=args.dry_run)
    print(json.dumps(res, indent=2, default=str))

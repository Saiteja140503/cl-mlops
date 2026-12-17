"""Register and stage promoted model versions via GTO tags."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path


def run(*cmd: str) -> str:
    """Execute a subprocess command and return stdout."""
    return subprocess.run(cmd, check=True, text=True, capture_output=True).stdout


def next_version(name: str, bump: str = "minor") -> str:
    """Compute next semantic version tag from GTO latest, defaulting to v1.0.0."""
    try:
        out = run("gto", "show", f"{name}@latest", "--ref").strip()
        if "@v" not in out:
            return "v1.0.0"
        major, minor, patch = map(int, out.split("@v")[1].split("."))
    except subprocess.CalledProcessError:
        return "v1.0.0"

    if bump == "major":
        return f"v{major + 1}.0.0"
    if bump == "minor":
        return f"v{major}.{minor + 1}.0"
    return f"v{major}.{minor}.{patch + 1}"


def _has_git_remote(name: str = "origin") -> bool:
    """Return True if the configured Git remote exists."""
    return (
        subprocess.run(["git", "remote", "get-url", name], capture_output=True, text=True).returncode
        == 0
    )


def register_and_stage(
    name: str,
    week: str,
    gate_result: dict,
    report_path: Path,
    model_card_path: Path | None = None,
    push: bool = True,
) -> str:
    """Commit lineage files, push DVC cache, register GTO version, and assign staging."""
    if not gate_result["promote"]:
        raise SystemExit("challenger failed promotion gates; not registering")

    version = next_version(name)
    files_to_add = ["dvc.lock", "params.yaml", str(report_path)]
    if model_card_path and model_card_path.exists():
        files_to_add.append(str(model_card_path))

    run("git", "add", *files_to_add)
    run("git", "commit", "-m", f"model: {name} {version} from {week}", "--allow-empty")
    if push:
        run("dvc", "push")

    payload = {
        "week": week,
        "checks": gate_result["checks"],
        "model_card": str(model_card_path) if model_card_path else None,
    }
    msg = json.dumps(payload)[:4000]
    run("gto", "register", name, "--version", version, "--message", msg)
    run("gto", "assign", name, "--version", version, "--stage", "staging")
    if push and _has_git_remote():
        run("git", "push", "--follow-tags")
        run("git", "push", "origin", "--tags")
    return version

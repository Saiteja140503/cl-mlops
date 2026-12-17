"""T-9.4: Alertmanager webhook that triggers automatic GTO rollback within 24h of deploy."""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

from fastapi import FastAPI

app = FastAPI(title="cl-mlops Auto-Rollback Webhook")
DEPLOY_META = Path("reports/last_deploy.json")


def previous_prod_version(name: str = "yolo-detector") -> str | None:
    """Read GTO history and return the version prior to the current #prod tag."""
    out = subprocess.check_output(["gto", "history", name], text=True)
    versions: list[str] = []
    for line in out.splitlines():
        if "@v" in line:
            token = [t for t in line.split() if "@v" in t]
            if token:
                ver = token[0].split("@")[-1]
                if ver not in versions:
                    versions.append(ver)
    return versions[1] if len(versions) >= 2 else None


def perform_rollback(target_version: str, name: str = "yolo-detector") -> None:
    """Assign prod stage back to target_version and push tags to trigger CD."""
    subprocess.run(["gto", "assign", name, "--version", target_version, "--stage", "prod"], check=True)
    subprocess.run(["git", "push", "origin", "--tags"], check=True)


@app.post("/alert")
async def on_alert(payload: dict) -> dict:
    """Handle Alertmanager webhook; roll back if alert fired within 24h of last deploy."""
    alerts = payload.get("alerts", [])
    firing = [a for a in alerts if a.get("status") == "firing"]
    if not firing:
        return {"status": "ignored", "reason": "no firing alerts"}

    if DEPLOY_META.exists():
        meta = json.loads(DEPLOY_META.read_text())
        age_hours = (time.time() - float(meta.get("deployed_at", 0))) / 3600.0
        if age_hours > 24.0:
            return {"status": "ignored", "reason": f"deploy age {age_hours:.1f}h > 24h"}

    target = os.environ.get("ROLLBACK_TARGET_VERSION") or previous_prod_version()
    if not target:
        return {"status": "error", "reason": "no previous version found in GTO history"}

    perform_rollback(target)
    return {"status": "rolled_back", "target_version": target}

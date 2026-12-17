"""MLflow lineage, hardware tagging, and reproducibility helpers."""

from __future__ import annotations

import os
import subprocess
import sys

import torch


def sh(cmd: list[str], default: str = "unknown") -> str:
    """Run a command and return stripped stdout, falling back to default on error."""
    try:
        return subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return default


def hardware_tags() -> dict[str, str]:
    """Capture GPU name, CUDA version, and optional Docker image digest."""
    has_cuda = torch.cuda.is_available()
    return {
        "gpu_name": torch.cuda.get_device_name(0) if has_cuda else "cpu",
        "cuda_version": str(torch.version.cuda or "none"),
        "python_version": sys.version.split()[0],
        "docker_image_digest": os.environ.get("DOCKER_IMAGE_DIGEST", "local"),
    }


def lineage_tags(week: str, exp_name: str, data_version: str, init_mode: str) -> dict[str, str]:
    """Build standard lineage tags required on every MLflow run."""
    return {
        "week": week,
        "dvc_exp_name": exp_name,
        "git_sha": sh(["git", "rev-parse", "HEAD"]),
        "data_version": data_version,
        "init": init_mode,
        "trigger": os.environ.get("CL_TRIGGER", "manual"),
        **hardware_tags(),
    }

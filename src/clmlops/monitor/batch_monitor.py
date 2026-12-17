"""Nightly batch monitoring job: drift push, daily labelling sampler, and labelled mAP."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from prometheus_client import CollectorRegistry, Gauge, push_to_gateway

from clmlops.serve.metrics import iou_matched_f1


def push_drift(report: dict, gateway: str = "localhost:9091") -> None:
    """Push batch drift and delayed-label performance metrics to Prometheus Pushgateway."""
    reg = CollectorRegistry()
    g = lambda n, d: Gauge(n, d, registry=reg)  # noqa: E731

    emb = report.get("embeddings", {})
    props = report.get("properties", {})
    g("drift_domain_auc", "Domain-classifier AUC vs reference").set(float(emb.get("auc", 0.5)))
    g("drift_mmd_p", "MMD permutation p-value").set(float(emb.get("mmd_p", 1.0)))
    g("drift_brightness_psi", "Brightness PSI").set(
        float(props.get("brightness", {}).get("psi", 0.0))
    )
    g("est_labelled_map50_95", "Estimated performance on the labelled live sample").set(
        float(report.get("labelled_sample_map", float("nan")))
    )
    if "human_correction_rate" in report:
        g("human_correction_rate", "Share of sampled boxes corrected by reviewers").set(
            float(report["human_correction_rate"])
        )
    push_to_gateway(gateway, job="batch_monitor", registry=reg)


def sample_for_daily_labelling(
    records: list[dict],
    fraction: float = 0.02,
    min_samples: int = 10,
    seed: int = 42,
) -> list[dict]:
    """Stratified daily sample across low/mid/high confidence bands (T-9.5)."""
    if not records:
        return []
    rng = random.Random(seed)
    target = max(min(len(records), min_samples), int(round(len(records) * fraction)))
    bands: dict[str, list[dict]] = {"low": [], "mid": [], "high": []}
    for r in records:
        confs = r.get("conf", [])
        mean_c = sum(confs) / len(confs) if confs else 0.0
        if mean_c < 0.4:
            bands["low"].append(r)
        elif mean_c < 0.7:
            bands["mid"].append(r)
        else:
            bands["high"].append(r)

    per_band = max(1, target // 3)
    picked: list[dict] = []
    for key in ("low", "mid", "high"):
        pool = list(bands[key])
        rng.shuffle(pool)
        picked.extend(pool[:per_band])
    if len(picked) < target:
        picked_ids = {r["id"] for r in picked}
        rest = [r for r in records if r["id"] not in picked_ids]
        rng.shuffle(rest)
        picked.extend(rest[: target - len(picked)])
    return picked[:target]


def compute_labelled_map(predictions: list[dict], ground_truths: dict[str, dict]) -> dict:
    """Compute IoU-matched mAP proxy and human-correction rate on a labelled live sample."""
    scores: list[float] = []
    corrected = 0
    for pred in predictions:
        rid = pred["id"]
        if rid not in ground_truths:
            continue
        gt = ground_truths[rid]
        f1 = iou_matched_f1(gt, pred)
        scores.append(f1)
        if f1 < 0.99:
            corrected += 1
    if not scores:
        return {"labelled_sample_map": float("nan"), "human_correction_rate": 0.0, "n": 0}
    return {
        "labelled_sample_map": sum(scores) / len(scores),
        "human_correction_rate": corrected / len(scores),
        "n": len(scores),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Push drift report metrics to Pushgateway.")
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--gateway", default="localhost:9091")
    args = parser.parse_args()
    rep = json.loads(args.report.read_text())
    push_drift(rep, gateway=args.gateway)
    print(f"Pushed {args.report} to {args.gateway}")

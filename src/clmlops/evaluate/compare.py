"""Promotion gates, bootstrap confidence intervals, and Markdown summary tables."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml


def bootstrap_gain_ci(
    champ_scores: list[float],
    chall_scores: list[float],
    n_resamples: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict:
    """Compute bootstrap confidence interval for mean(challenger - champion) over paired images."""
    c = np.asarray(champ_scores, dtype=float)
    x = np.asarray(chall_scores, dtype=float)
    n = min(len(c), len(x))
    if n == 0:
        return {"low": 0.0, "median": 0.0, "high": 0.0, "pass": False, "n": 0}
    diff = x[:n] - c[:n]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    boot_means = diff[idx].mean(axis=1)
    low = float(np.quantile(boot_means, alpha))
    med = float(np.quantile(boot_means, 0.5))
    high = float(np.quantile(boot_means, 1.0 - alpha))
    return {"low": low, "median": med, "high": high, "pass": low > 0.0, "n": n}


def apply_gates(rep: dict, cfg: dict) -> dict:
    """Apply all configured promotion gates including slices, latency, size, and bootstrap CI."""
    g, m = cfg["gates"], cfg["primary_metric"]
    S = rep["sets"]
    checks: list[dict] = []

    def add(name: str, ok: bool, detail: str) -> None:
        checks.append({"gate": name, "pass": bool(ok), "detail": detail})

    if "new_week" in S:
        gain = S["new_week"]["challenger"][m] - S["new_week"]["champion"][m]
        add("new_week_gain", gain >= g["new_week_min_gain"], f"{gain:+.4f}")

        c_scores = S["new_week"]["champion"].get("per_image_scores", [])
        x_scores = S["new_week"]["challenger"].get("per_image_scores", [])
        if c_scores and x_scores:
            ci = bootstrap_gain_ci(
                c_scores,
                x_scores,
                n_resamples=int(g.get("bootstrap_resamples", 1000)),
                alpha=float(g.get("bootstrap_alpha", 0.05)),
            )
            add(
                "new_week_bootstrap_ci",
                ci["pass"],
                f"5th pct {ci['low']:+.4f} (median {ci['median']:+.4f}, n={ci['n']})",
            )

    if "golden" in S:
        drop = S["golden"]["champion"][m] - S["golden"]["challenger"][m]
        add("golden_regression", drop <= g["golden_max_drop"], f"{-drop:+.4f}")

    for sl, rule in g.get("slices", {}).items():
        key = rule.get("metric", m)
        if key.startswith("per_class:"):
            cls = key.split(":", 1)[1]
            golden_set = S.get("golden", {})
            val = golden_set.get("challenger", {}).get("per_class_map50_95", {}).get(cls, 0.0)
            add(f"slice:{sl}", val >= rule["min"], f"{val:.4f} >= {rule['min']}")
        elif sl in S:
            val = S[sl]["challenger"][key]
            add(f"slice:{sl}", val >= rule["min"], f"{val:.4f} >= {rule['min']}")

    lat_c = rep["latency"]["champion"]["p95"]
    lat_x = rep["latency"]["challenger"]["p95"]
    add("latency_p95", lat_x <= g["max_latency_p95_ms"], f"{lat_x:.1f} ms")
    if lat_c > 0:
        add(
            "latency_regression",
            lat_x <= lat_c * (1.0 + g["max_latency_regression_pct"] / 100.0),
            f"{lat_c:.1f} -> {lat_x:.1f} ms",
        )
    add(
        "size",
        rep["size_mb"]["challenger"] <= g["max_size_mb"],
        f"{rep['size_mb']['challenger']:.1f} MB",
    )

    return {"promote": all(c["pass"] for c in checks), "checks": checks}


def format_markdown_summary(week: str, rep: dict, gate_result: dict) -> str:
    """Render promotion report and checks as a Markdown table."""
    lines = [
        f"# Promotion Report — {week}",
        "",
        f"**Decision:** {'PROMOTE' if gate_result['promote'] else 'REJECT'}",
        "",
        "## Evaluation Sets",
        "",
        "| Set | Champion mAP50-95 | Challenger mAP50-95 | Delta |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for name, pair in rep.get("sets", {}).items():
        c_val = pair["champion"].get("map50_95", 0.0)
        x_val = pair["challenger"].get("map50_95", 0.0)
        lines.append(f"| `{name}` | {c_val:.4f} | {x_val:.4f} | {x_val - c_val:+.4f} |")

    lines.extend(
        [
            "",
            "## Promotion Gates",
            "",
            "| Gate | Status | Detail |",
            "| :--- | :---: | :--- |",
        ]
    )
    for c in gate_result["checks"]:
        status = "PASS" if c["pass"] else "FAIL"
        lines.append(f"| `{c['gate']}` | {status} | {c['detail']} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Apply promotion gates to a comparison report.")
    parser.add_argument("--week", required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/promotion.yaml"))
    args = parser.parse_args()

    rep = json.loads(args.report.read_text())
    cfg = yaml.safe_load(args.config.read_text())
    gates = apply_gates(rep, cfg)
    Path("reports").mkdir(exist_ok=True)
    Path(f"reports/promotion_{args.week}.json").write_text(
        json.dumps({"report": rep, "gates": gates}, indent=2)
    )
    md = format_markdown_summary(args.week, rep, gates)
    Path(f"reports/promotion_{args.week}.md").write_text(md)
    print(md)

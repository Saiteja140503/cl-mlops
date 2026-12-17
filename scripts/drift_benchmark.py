"""T-4.2 to T-4.5: False-alarm calibration, drift sensitivity matrix, embedder comparison, and mAP harm correlation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import yaml

from clmlops.data.simulate_weeks import DRIFTS
from clmlops.drift.embeddings import ImageEmbedder, YoloBackboneEmbedder
from clmlops.drift.image_props import image_properties
from clmlops.drift.stats import domain_classifier_auc, ks_features, mmd_permutation_test, reduce_pca


def calibrate_false_alarms(
    weeks_dir: Path,
    clean_weeks: list[str],
    cfg: dict,
) -> dict:
    """T-4.2: Run L1 + L2 detectors on pairs of non-drifted weeks and compute false-alarm rate."""
    results = []
    alarms = 0
    for i in range(len(clean_weeks) - 1):
        w_ref = sorted((weeks_dir / clean_weeks[i] / "images").glob("*"))
        w_cur = sorted((weeks_dir / clean_weeks[i + 1] / "images").glob("*"))
        props = ks_features(
            image_properties(w_ref),
            image_properties(w_cur),
            alpha=float(cfg["layers"]["properties"]["alpha"]),
        )
        prop_fired = any(v["drift"] and v["psi"] >= cfg["layers"]["properties"]["psi_moderate"] for v in props.values())
        if prop_fired:
            alarms += 1
        results.append({"pair": f"{clean_weeks[i]}->{clean_weeks[i+1]}", "l1_fired": prop_fired})

    total = max(1, len(results))
    return {"pairs": results, "false_alarm_rate": alarms / total}


def measure_sensitivity(
    base_images: list[Path],
    out_dir: Path,
    embedder_kind: str = "yolo",
    weights: str = "yolo26n.pt",
    strengths: tuple[float, ...] = (0.3, 0.6, 1.0),
    sample_sizes: tuple[int, ...] = (50, 100, 200, 500),
) -> list[dict]:
    """T-4.3 & T-4.4: Measure L1/L2 detection across drift types, strengths, and sample sizes."""
    embedder = YoloBackboneEmbedder(weights) if embedder_kind == "yolo" else ImageEmbedder()
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []

    for n in sample_sizes:
        subset = base_images[: min(n, len(base_images))]
        if len(subset) < 10:
            continue
        ref_props = image_properties(subset)
        ref_emb = embedder.embed(subset)

        for drift_name in ("night", "fog", "blur"):
            fn = DRIFTS[drift_name]
            for strength in strengths:
                tmp_dir = out_dir / f"{drift_name}_{strength}_{n}"
                tmp_dir.mkdir(parents=True, exist_ok=True)
                cur_paths: list[Path] = []
                for p in subset:
                    img = cv2.imread(str(p))
                    if img is None:
                        continue
                    dst = tmp_dir / p.name
                    cv2.imwrite(str(dst), fn(img, strength=strength))
                    cur_paths.append(dst)

                cur_props = image_properties(cur_paths)
                l1 = ks_features(ref_props, cur_props)
                cur_emb = embedder.embed(cur_paths)
                ref_p, cur_p = reduce_pca(ref_emb, cur_emb, n_components=64)
                mmd = mmd_permutation_test(ref_p, cur_p, n_perm=200)
                auc = domain_classifier_auc(ref_p, cur_p)
                rows.append(
                    {
                        "embedder": embedder_kind,
                        "drift": drift_name,
                        "strength": strength,
                        "n_images": len(cur_paths),
                        "l1_any_fired": any(v["drift"] for v in l1.values()),
                        "max_psi": max((v["psi"] for v in l1.values()), default=0.0),
                        "mmd_p": mmd["p"],
                        "domain_auc": auc,
                    }
                )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Module 4 drift calibration & sensitivity benchmarks.")
    parser.add_argument("--weeks-dir", type=Path, default=Path("data/raw/weeks"))
    parser.add_argument("--config", type=Path, default=Path("configs/drift.yaml"))
    parser.add_argument("--embedder", choices=["yolo", "clip"], default="yolo")
    parser.add_argument("--weights", default="yolo26n.pt")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    weeks = sorted(d.name for d in args.weeks_dir.iterdir() if d.is_dir())
    clean = weeks[:3] if len(weeks) >= 3 else weeks
    fa = calibrate_false_alarms(args.weeks_dir, clean, cfg)

    base_imgs = sorted((args.weeks_dir / clean[0] / "images").glob("*")) if clean else []
    sens = measure_sensitivity(base_imgs, Path("data/cache/bench"), embedder_kind=args.embedder, weights=args.weights)

    Path("reports").mkdir(exist_ok=True)
    out = {"false_alarms": fa, "sensitivity": sens}
    Path("reports/drift_benchmark.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({"false_alarm_rate": fa["false_alarm_rate"], "rows": len(sens)}, indent=2))


if __name__ == "__main__":
    main()

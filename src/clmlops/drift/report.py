"""Human-readable drift HTML report via Evidently 0.7+."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def evidently_report(ref_feats: dict, cur_feats: dict, out_html: str | Path) -> None:
    """Render image-property and prediction features as an Evidently HTML report."""
    from evidently import Report
    from evidently.presets import DataDriftPreset

    ref = pd.DataFrame(ref_feats)
    cur = pd.DataFrame(cur_feats)
    report = Report([DataDriftPreset()])
    snapshot = report.run(cur, ref)
    Path(out_html).parent.mkdir(parents=True, exist_ok=True)
    snapshot.save_html(str(out_html))

"""Track B: Human preference schema and JSONL serialization for DPO training."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, Field


class Preference(BaseModel):
    """A single pairwise human preference record."""

    id: str
    prompt: str
    chosen: str
    rejected: str
    source: str  # "ab_test" | "user_edit" | "annotator"
    annotator_id: str | None = None
    model_versions: dict[str, str]
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


def to_dpo_rows(prefs: list[Preference]) -> list[dict]:
    """Convert Preference records into TRL DPOTrainer format."""
    return [{"prompt": p.prompt, "chosen": p.chosen, "rejected": p.rejected} for p in prefs]


def save_preferences_jsonl(prefs: list[Preference], out_path: Path) -> Path:
    """Persist preferences as JSON Lines under data/preferences/<week>.jsonl."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [p.model_dump_json() for p in prefs]
    out_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return out_path


def load_preferences_jsonl(path: Path) -> list[Preference]:
    """Load Preference records from a JSONL file."""
    return [
        Preference.model_validate(json.loads(line))
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

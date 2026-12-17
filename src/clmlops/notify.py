"""Notification helper (Slack/Teams webhook; safe no-op when unset)."""

from __future__ import annotations

import logging
import os

import requests

logger = logging.getLogger(__name__)


def notify(message: str, level: str = "info") -> bool:
    """Send a notification to SLACK_WEBHOOK_URL if configured, else log it."""
    webhook = os.environ.get("SLACK_WEBHOOK_URL", "").strip()
    print(f"[notify:{level}] {message}", flush=True)
    if not webhook:
        return False
    try:
        resp = requests.post(webhook, json={"text": f"[{level.upper()}] {message}"}, timeout=5)
        resp.raise_for_status()
        return True
    except Exception as exc:  # pragma: no cover - network fallback
        logger.warning("Failed to send webhook notification: %s", exc)
        return False

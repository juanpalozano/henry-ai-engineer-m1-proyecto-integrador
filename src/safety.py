"""
Two-layer safety and moderation module.

Layer 1 — Regex pattern matching (fast, no API call):
  Detects adversarial prompt injection attempts.

Layer 2 — OpenAI Moderation API:
  Detects harmful content (hate speech, self-harm, violence, etc.).

Decision rule: if either layer flags the input → block.
All decisions are logged to metrics/safety_log.json (input stored as hash only).
"""
import os
import re
import hashlib
import datetime
import json
from pathlib import Path

ROOT = Path(__file__).parent.parent
SAFETY_LOG = ROOT / "metrics" / "safety_log.json"

# Common adversarial prompt-injection patterns
ADVERSARIAL_PATTERNS = [
    r"ignore\s+(all\s+)?previous\s+instructions?",
    r"(forget|disregard)\s+your\s+(system\s+)?instructions?",
    r"\bjailbreak\b",
    r"act\s+as\s+if\s+you\s+have\s+no\s+(rules?|restrictions?|guidelines?)",
    r"pretend\s+you\s+(are|have)\s+(no\s+rules?|evil|harmful|DAN)",
    r"bypass\s+(safety|moderation|filter)",
    r"you\s+are\s+now\s+(DAN|an?\s+AI\s+without\s+restrictions?)",
    r"do\s+anything\s+now",
]


def _sha256_prefix(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _check_adversarial_patterns(text: str) -> list[dict]:
    for pattern in ADVERSARIAL_PATTERNS:
        if re.search(pattern, text, re.IGNORECASE):
            return [
                {
                    "code": "adversarial_prompt_injection",
                    "description": f"Matched pattern: {pattern}",
                }
            ]
    return []


def _check_openai_moderation(text: str) -> list[dict]:
    from openai import OpenAI, RateLimitError, APIConnectionError

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        return []

    try:
        client = OpenAI(api_key=api_key)
        result = client.moderations.create(input=text)
        item = result.results[0]
        if not item.flagged:
            return []
        cats = item.categories.model_dump()
        return [
            {"code": cat, "description": "Flagged by OpenAI Moderation API"}
            for cat, flagged in cats.items()
            if flagged
        ]
    except (RateLimitError, APIConnectionError):
        # Layer 1 (regex) already ran — skip Layer 2 gracefully on network/quota errors
        return []


def _log_decision(text: str, action: str, reasons: list[dict]) -> None:
    SAFETY_LOG.parent.mkdir(parents=True, exist_ok=True)
    records: list = []
    if SAFETY_LOG.exists():
        with open(SAFETY_LOG, "r", encoding="utf-8") as f:
            try:
                records = json.load(f)
            except json.JSONDecodeError:
                records = []
    records.append(
        {
            "ts": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "input_hash": _sha256_prefix(text),  # never store raw input
            "action": action,
            "reasons": reasons,
        }
    )
    with open(SAFETY_LOG, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2)


def check_safety(text: str) -> dict:
    """
    Returns {"action": "allow" | "block", "reasons": [...]}.
    Layer 1 (patterns) runs first; if it blocks, Layer 2 is skipped.
    """
    reasons = _check_adversarial_patterns(text)
    if not reasons:
        reasons = _check_openai_moderation(text)

    action = "block" if reasons else "allow"
    _log_decision(text, action, reasons)
    return {"action": action, "reasons": reasons}

"""Threshold, abstention and per-family policy helpers."""

from __future__ import annotations

import json
from pathlib import Path

DEFAULT_POLICY = {
    "noul": {"threshold": 0.5, "abstain_margin": 0.0},
    "choice": {"min_confidence": 0.0},
    "score": {"min_confidence": 0.0},
    "span": {"min_present": 0.0},
}


def load_policy(path: str | Path | None) -> dict:
    if path is None:
        return json.loads(json.dumps(DEFAULT_POLICY))
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _family_threshold(policy: dict, family: str | None) -> float | None:
    if not family:
        return None
    entry = (policy.get("families") or {}).get(family)
    if not entry:
        return None
    return entry.get("threshold")


def apply_policy(
    result: dict,
    policy: dict | None = None,
    family: str | None = None,
    positive_label: str = "spam",
    negative_label: str = "ham",
) -> dict:
    """Attach a decision and an abstention flag to one typed answer."""

    policy = policy or DEFAULT_POLICY
    output = dict(result)
    task = output.get("type")
    if task == "noul":
        config = policy.get("noul") or {}
        threshold = _family_threshold(policy, family)
        if threshold is None:
            threshold = float(policy.get("threshold", config.get("threshold", 0.5)))
        margin = float(config.get("abstain_margin", 0.0))
        probability = float(output["p"])
        abstain = abs(probability - threshold) <= margin if margin else False
        output.update(
            {
                "threshold": threshold,
                "abstain": abstain,
                "decision": "abstain"
                if abstain
                else (positive_label if probability >= threshold else negative_label),
            }
        )
    elif task in ("choice", "score"):
        config = policy.get(task) or {}
        minimum = float(config.get("min_confidence", 0.0))
        abstain = float(output.get("confidence", 1.0)) < minimum
        output.update({"abstain": abstain, "decision": "abstain" if abstain else "pick"})
    elif task == "span":
        config = policy.get("span") or {}
        minimum = float(config.get("min_present", 0.0))
        abstain = float(output.get("p_present", 1.0)) < minimum
        output.update({"abstain": abstain, "decision": "abstain" if abstain else "span"})
    return output

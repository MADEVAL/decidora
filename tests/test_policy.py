"""Threshold and abstention policy tests."""

from __future__ import annotations

from decidora.policy import apply_policy


def test_noul_global_threshold() -> None:
    policy = {"threshold": 0.8, "noul": {"threshold": 0.8, "abstain_margin": 0.0}}
    assert apply_policy({"type": "noul", "p": 0.9}, policy)["decision"] == "spam"
    assert apply_policy({"type": "noul", "p": 0.7}, policy)["decision"] == "ham"


def test_noul_family_override_and_abstention() -> None:
    policy = {
        "threshold": 0.5,
        "noul": {"threshold": 0.5, "abstain_margin": 0.05},
        "families": {"newsletter": {"threshold": 0.9}},
    }
    result = apply_policy({"type": "noul", "p": 0.88}, policy, family="newsletter")
    assert result["threshold"] == 0.9
    assert result["decision"] == "abstain"
    assert result["abstain"] is True


def test_low_confidence_choice_abstains() -> None:
    policy = {"choice": {"min_confidence": 0.5}}
    result = apply_policy({"type": "choice", "confidence": 0.2}, policy)
    assert result["abstain"] is True


def test_span_low_present_abstains() -> None:
    policy = {"span": {"min_present": 0.2}}
    assert apply_policy({"type": "span", "p_present": 0.1}, policy)["abstain"] is True

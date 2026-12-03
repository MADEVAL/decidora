"""Metric tests."""

from __future__ import annotations

import numpy as np

from decidora.metrics import (
    accuracy,
    brier_score,
    expected_calibration_error,
    mean_absolute_error,
    roc_auc,
    span_exact,
    span_overlap,
    span_partial,
)


def test_basic_metrics() -> None:
    probs = np.array([[0.9, 0.1], [0.2, 0.8]])
    labels = np.array([0, 1])
    assert accuracy(probs.argmax(1), labels) == 1.0
    assert abs(brier_score(probs, labels) - 0.05) < 1e-9
    assert 0.0 <= expected_calibration_error(probs, labels) <= 1.0
    assert mean_absolute_error(np.array([0.0, 1.0]), np.array([0.5, 1.0])) == 0.25
    assert roc_auc(np.array([0.1, 0.9, 0.8, 0.2]), np.array([0, 1, 1, 0])) == 1.0
    assert roc_auc(np.array([0.5, 0.5]), np.array([0, 1])) == 0.5


def test_span_metrics() -> None:
    assert span_exact((1, 2), (1, 2))
    assert span_overlap((1, 3), (2, 5)) == 2
    assert span_partial((1, 3), (2, 5))
    assert not span_partial((1, 2), (4, 5))
    assert span_exact(None, None)

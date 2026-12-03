"""Evaluation metrics for typed decisions."""

from __future__ import annotations

import numpy as np


def accuracy(predictions: np.ndarray, labels: np.ndarray) -> float:
    predictions = np.asarray(predictions)
    labels = np.asarray(labels)
    if predictions.size == 0:
        return 0.0
    return float((predictions == labels).mean())


def brier_score(probabilities: np.ndarray, labels: np.ndarray) -> float:
    probabilities = np.asarray(probabilities, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    if probabilities.size == 0:
        return 0.0
    one_hot = np.zeros_like(probabilities)
    one_hot[np.arange(len(labels)), labels] = 1.0
    return float(((probabilities - one_hot) ** 2).sum(axis=1).mean())


def expected_calibration_error(
    probabilities: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 10,
) -> float:
    probabilities = np.asarray(probabilities, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    if probabilities.size == 0:
        return 0.0
    confidence = probabilities.max(axis=1)
    correct = probabilities.argmax(axis=1) == labels
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    error = 0.0
    for low, high in zip(edges[:-1], edges[1:]):
        if high == 1.0:
            mask = (confidence >= low) & (confidence <= high)
        else:
            mask = (confidence >= low) & (confidence < high)
        if not mask.any():
            continue
        error += mask.mean() * abs(correct[mask].mean() - confidence[mask].mean())
    return float(error)


def roc_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Rank-based AUROC with average ranks for ties."""

    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels).astype(bool)
    positives = int(labels.sum())
    negatives = int(len(labels) - positives)
    if positives == 0 or negatives == 0:
        return 0.0

    order = np.argsort(scores, kind="mergesort")
    ordered = scores[order]
    ranks = np.empty(len(scores), dtype=np.float64)
    index = 0
    while index < len(scores):
        end = index + 1
        while end < len(scores) and ordered[end] == ordered[index]:
            end += 1
        ranks[order[index:end]] = (index + end + 1) / 2.0
        index = end
    positive_rank_sum = ranks[labels].sum()
    return float((positive_rank_sum - positives * (positives + 1) / 2.0) / (positives * negatives))


def mean_absolute_error(predictions: np.ndarray, targets: np.ndarray) -> float:
    predictions = np.asarray(predictions, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)
    if predictions.size == 0:
        return 0.0
    return float(np.abs(predictions - targets).mean())


def span_exact(predicted: tuple[int, int] | None, gold: tuple[int, int] | None) -> bool:
    return predicted == gold


def span_overlap(predicted: tuple[int, int] | None, gold: tuple[int, int] | None) -> int:
    if predicted is None or gold is None:
        return 0
    start = max(predicted[0], gold[0])
    end = min(predicted[1], gold[1])
    return max(0, end - start + 1)


def span_partial(predicted: tuple[int, int] | None, gold: tuple[int, int] | None) -> bool:
    if predicted is None or gold is None:
        return predicted == gold
    return span_overlap(predicted, gold) > 0

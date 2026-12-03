"""Few-shot prototype corrections that do not change model weights."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

K_BUCKETS = (1, 2, 4, 8)
LAMBDAS = (0.0, 0.25, 0.5, 1.0, 2.0)


def bucket_k(count: int) -> int:
    return sum(1 for edge in K_BUCKETS if count > edge)


def _as_vectors(lists: Sequence[Sequence[Sequence[float]]]) -> list[np.ndarray]:
    return [np.asarray([np.asarray(v, dtype=np.float64) for v in group]) for group in lists]


def mean_vector(vectors: Sequence[Sequence[float]]) -> np.ndarray:
    if not vectors:
        raise ValueError("cannot average an empty list")
    return np.asarray(vectors, dtype=np.float64).mean(axis=0)


def _cosine_centered(a: np.ndarray, b: np.ndarray, center: np.ndarray) -> float:
    x = a - center
    y = b - center
    denominator = math.sqrt(float(x @ x) * float(y @ y))
    return float(x @ y) / (denominator or 1e-12)


def _terms(
    query: np.ndarray,
    groups: Sequence[np.ndarray],
    center: np.ndarray,
    beta: Sequence[float],
) -> list[float]:
    terms = []
    for group in groups:
        if len(group) == 0:
            terms.append(0.0)
        else:
            terms.append(
                beta[bucket_k(len(group))] * _cosine_centered(query, group.mean(axis=0), center)
            )
    return terms


def _lambda_for(
    groups: Sequence[np.ndarray],
    center: np.ndarray,
    beta: Sequence[float],
    base_logits: Sequence[Sequence[float]] | None,
) -> float:
    if base_logits is None:
        return 0.25
    flat = [(k, j) for k, group in enumerate(groups) for j in range(len(group))]
    if len(flat) < 2:
        return 0.25

    best, best_ll = 0.0, -math.inf
    for lam in LAMBDAS:
        ll = 0.0
        for k, j in flat:
            rest = [
                np.delete(group, j, axis=0) if kk == k else group
                for kk, group in enumerate(groups)
            ]
            terms = _terms(groups[k][j], rest, center, beta)
            logits = np.asarray(base_logits[k][j], dtype=np.float64) + lam * np.asarray(terms)
            peak = logits.max()
            log_norm = peak + math.log(np.exp(logits - peak).sum())
            ll += float(logits[k] - log_norm)
        if ll > best_ll + 1e-9:
            best, best_ll = lam, ll
    return best


def make_protos(
    lists: Sequence[Sequence[Sequence[float]]],
    beta: Sequence[float],
    center: Sequence[float] | None = None,
    base_logits: Sequence[Sequence[Sequence[float]]] | None = None,
) -> dict | None:
    """Build one prototype per option.

    ``lists`` holds example vectors for each option. ``base_logits`` is
    optional and parallel to ``lists``; when present, the trust weight
    ``lam`` is chosen by leave-one-out log-likelihood.
    """

    if not lists or not any(len(group) for group in lists):
        return None
    if len(beta) < len(K_BUCKETS) + 1:
        raise ValueError("beta must have five coefficients")
    groups = _as_vectors(lists)
    dim = len(groups[next(i for i, group in enumerate(groups) if len(group))][0])
    if center is None:
        all_vectors = np.concatenate([group for group in groups if len(group)], axis=0)
        center_vec = all_vectors.mean(axis=0)
    else:
        center_vec = np.asarray(center, dtype=np.float64)
    if center_vec.shape != (dim,):
        raise ValueError("center has the wrong dimension")

    vectors = np.zeros((len(groups), dim), dtype=np.float64)
    counts = [len(group) for group in groups]
    for index, group in enumerate(groups):
        if len(group):
            vectors[index] = group.mean(axis=0)
    lam = _lambda_for(groups, center_vec, beta, base_logits)
    return {
        "vectors": vectors,
        "counts": counts,
        "center": center_vec,
        "lam": lam,
    }


def apply_proto_logits(
    logits: Sequence[float],
    query_vector: Sequence[float],
    protos: dict | None,
    beta: Sequence[float],
) -> np.ndarray:
    """Add the prototype term to option logits."""

    result = np.asarray(logits, dtype=np.float64).copy()
    if protos is None:
        return result
    vectors = np.asarray(protos["vectors"], dtype=np.float64)
    if result.shape != (len(vectors),):
        raise ValueError("logits and prototypes have different option counts")
    query = np.asarray(query_vector, dtype=np.float64)
    center = np.asarray(protos["center"], dtype=np.float64)
    for index, count in enumerate(protos["counts"]):
        if count == 0:
            continue
        term = _cosine_centered(query, vectors[index], center)
        result[index] += protos["lam"] * beta[bucket_k(count)] * term
    return result

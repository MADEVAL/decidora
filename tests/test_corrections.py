"""Few-shot correction tests."""

from __future__ import annotations

import numpy as np
import pytest

from decidora.corrections import apply_proto_logits, bucket_k, make_protos

BETA = [5.0, 4.0, 3.0, 2.0, 5.0]


def test_bucket_k() -> None:
    assert bucket_k(0) == 0
    assert bucket_k(1) == 0
    assert bucket_k(2) == 1
    assert bucket_k(4) == 2
    assert bucket_k(9) == 4


def test_make_protos_and_apply() -> None:
    lists = [
        [np.array([1.0, 0.0]), np.array([0.9, 0.1])],
        [np.array([0.0, 1.0]), np.array([0.1, 0.9])],
    ]
    protos = make_protos(lists, BETA)
    assert protos is not None
    assert protos["vectors"].shape == (2, 2)
    assert protos["counts"] == [2, 2]
    assert 0.0 <= protos["lam"] <= 2.0

    logits = apply_proto_logits([0.0, 0.0], [0.8, 0.2], protos, BETA)
    assert logits.shape == (2,)
    assert not np.allclose(logits, [0.0, 0.0])


def test_protos_with_base_logits() -> None:
    lists = [[np.array([1.0, 0.0])], [np.array([0.0, 1.0])]]
    base = [[[0.0, 0.0]], [[0.0, 0.0]]]
    protos = make_protos(lists, BETA, base_logits=base)
    assert protos is not None
    assert protos["lam"] in (0.0, 0.25, 0.5, 1.0, 2.0)


def test_rejects_bad_beta() -> None:
    with pytest.raises(ValueError):
        make_protos([[np.array([1.0])]], [1.0])

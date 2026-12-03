"""Task quota sampler tests."""

from __future__ import annotations

from collections import Counter

from decidora.data import TaskBatchSampler


def test_natural_sampler_is_homogeneous() -> None:
    tasks = ["span"] * 9 + ["noul"] * 3
    sampler = TaskBatchSampler(tasks, batch_size=3, shuffle=True, seed=0)
    for batch in sampler:
        assert len({tasks[index] for index in batch}) == 1


def test_quotas_oversample_small_heads() -> None:
    tasks = ["span"] * 400 + ["noul"] * 20 + ["choice"] * 20 + ["score"] * 20
    quotas = {"choice": 25, "noul": 25, "score": 15, "span": 35}
    sampler = TaskBatchSampler(tasks, batch_size=4, shuffle=True, seed=0, task_quotas=quotas)
    batches = list(sampler)
    assert len(batches) == 115
    counts = Counter(tasks[batch[0]] for batch in batches)
    assert set(counts) == set(quotas)
    assert counts["noul"] > 20 // 4
    assert counts["span"] < 100
    for batch in batches:
        assert len({tasks[index] for index in batch}) == 1


def test_quotas_ignore_absent_tasks() -> None:
    tasks = ["span"] * 20 + ["noul"] * 20
    sampler = TaskBatchSampler(
        tasks,
        batch_size=4,
        shuffle=True,
        seed=0,
        task_quotas={"choice": 50, "noul": 50},
    )
    assert all(tasks[index] == "noul" for batch in sampler for index in batch)

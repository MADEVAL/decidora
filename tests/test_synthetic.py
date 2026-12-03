"""Synthetic stack tests without an LLM."""

from __future__ import annotations

from pathlib import Path

import pytest

from decidora.synthetic import TemplateGenerator, build_dataset, find_model, find_server
from decidora.synthetic import llm


def test_template_generator_tasks() -> None:
    generator = TemplateGenerator(seed=1, use_mimesis=False)
    assert generator.choice().task == "choice"
    assert generator.noul().task == "noul"
    assert generator.score().task == "score"
    for _ in range(50):
        example = generator.span()
        if example is not None:
            assert example.task == "span"
            break


def test_build_dataset_without_llm() -> None:
    examples = build_dataset(target=40, llm_count=0, seed=2, use_mimesis=False)
    assert len(examples) == 40
    assert {example.split for example in examples} == {"train", "dev", "test"}
    assert len({(e.state, e.task, e.text, tuple(e.options), str(e.label)) for e in examples}) == 40


def test_find_model_uses_env_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model = tmp_path / "model.gguf"
    model.write_bytes(b"test")
    monkeypatch.setenv(llm.MODEL_ENV, str(model))
    assert find_model() == model


def test_find_model_requires_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(llm.MODEL_ENV, raising=False)
    monkeypatch.delenv(llm.MODEL_DIR_ENV, raising=False)
    with pytest.raises(FileNotFoundError, match=llm.MODEL_ENV):
        find_model()


def test_find_server_uses_env_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    server = tmp_path / "llama-server"
    server.write_bytes(b"test")
    monkeypatch.setenv(llm.SERVER_ENV, str(server))
    assert find_server() == server


def test_find_server_requires_env_or_path(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(llm.SERVER_ENV, raising=False)
    monkeypatch.setattr(llm.shutil, "which", lambda _: None)
    with pytest.raises(FileNotFoundError, match=llm.SERVER_ENV):
        find_server()

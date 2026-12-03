"""NumPy q4 runtime conformance tests."""

from __future__ import annotations

import subprocess
import sys
import textwrap

import numpy as np

from decidora import CharTokenizer, DecidoraConfig, DecidoraModel, Example, RequestEncoder
from decidora.inference import predict
from decidora.numpy_runtime import NumpyDecidora, predict_numpy, read_bundle_numpy
from decidora.quantize import load_bundle_model, write_bundle


def make_bundle(tmp_path):
    tokenizer = CharTokenizer.from_texts(["buy milk", "Which app?", "notes", "music", "meet at 6pm", "Extract the time."])
    config = DecidoraConfig(
        vocab_size=tokenizer.vocab_size,
        emb_dim=16,
        hidden_size=32,
        num_layers=1,
        num_heads=2,
        head_dim=24,
        ff_size=64,
        max_positions=128,
        state_max=32,
        question_max=32,
        option_max=8,
        span_max=4,
        p_q=32,
        dropout=0.0,
    )
    model = DecidoraModel(config).eval()
    write_bundle(model.state_dict(), config, tmp_path, dtype="q4")
    loaded_model, _, _ = load_bundle_model(tmp_path)
    state, loaded_config, _ = read_bundle_numpy(tmp_path)
    return loaded_model, tokenizer, state, loaded_config


def test_numpy_choice_matches_torch(tmp_path) -> None:
    model, tokenizer, state, config = make_bundle(tmp_path)
    encoder = RequestEncoder(tokenizer, config)
    numpy_model = NumpyDecidora(state, config)
    example = Example("buy milk", "choice", "Which app?", ["notes", "music"], 0)
    reference = predict(model, encoder, example, device="cpu")
    actual = predict_numpy(numpy_model, encoder, example)
    assert reference["pick"] == actual["pick"]
    assert np.max(np.abs(np.asarray(reference["probabilities"]) - np.asarray(actual["probabilities"]))) < 1e-4


def test_numpy_span_matches_torch(tmp_path) -> None:
    model, tokenizer, state, config = make_bundle(tmp_path)
    encoder = RequestEncoder(tokenizer, config)
    numpy_model = NumpyDecidora(state, config)
    example = Example("meet at 6pm", "span", "Extract the time.", label=(0, 0))
    reference = predict(model, encoder, example, device="cpu")
    actual = predict_numpy(numpy_model, encoder, example)
    assert reference["tok"] == actual["tok"]
    assert abs(reference["p_span"] - actual["p_span"]) < 1e-4


def test_numpy_empty_state_span(tmp_path) -> None:
    _, tokenizer, state, config = make_bundle(tmp_path)
    encoder = RequestEncoder(tokenizer, config)
    numpy_model = NumpyDecidora(state, config)
    result = predict_numpy(
        numpy_model, encoder, Example("", "span", "Extract the time.")
    )
    assert result["tok"] == [0, -1]
    assert result["text"] == ""
    assert result["p_present"] == 0.0


def test_numpy_runtime_imports_without_torch() -> None:
    code = textwrap.dedent(
        """
        import sys
        import importlib.abc

        class Block(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path, target=None):
                if fullname == "torch" or fullname.startswith("torch."):
                    raise ImportError("torch blocked")

        sys.meta_path.insert(0, Block())
        import decidora.numpy_runtime as runtime
        assert runtime.NumpyDecidora
        """
    )
    subprocess.run([sys.executable, "-c", code], check=True)

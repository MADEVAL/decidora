"""Answer with the torch-free NumPy runtime.

    python examples/numpy_answer.py models/decidora-13.8m-stage18/q4
"""

from __future__ import annotations

import sys

from decidora.data import Example, RequestEncoder
from decidora.numpy_runtime import NumpyDecidora, predict_numpy, read_bundle_numpy
from decidora.tokenizer import load_tokenizer

bundle = sys.argv[1] if len(sys.argv) > 1 else "fixtures/toy"
state, config, _ = read_bundle_numpy(bundle)
model = NumpyDecidora(state, config)
encoder = RequestEncoder(load_tokenizer(bundle + "/tokenizer.json"), config)

example = Example(
    state="Meet at 6pm in the lobby",
    task="span",
    text="Extract the time.",
    options=[],
    label=None,
)
print(predict_numpy(model, encoder, example))

"""Decidora: typed decision model.

Imports are lazy so ``decidora.numpy_runtime`` can run without PyTorch.
"""

__version__ = "0.8.0"

_LAZY = {
    "Batch": ("data", "Batch"),
    "CharTokenizer": ("tokenizer", "CharTokenizer"),
    "DecidoraConfig": ("config", "DecidoraConfig"),
    "DecidoraModel": ("model", "DecidoraModel"),
    "DEFAULT_POLICY": ("policy", "DEFAULT_POLICY"),
    "EncodedMulti": ("data", "EncodedMulti"),
    "Example": ("data", "Example"),
    "GuardConfig": ("guard", "GuardConfig"),
    "GuardModel": ("guard", "GuardModel"),
    "NumpyDecidora": ("numpy_runtime", "NumpyDecidora"),
    "Pipeline": ("pipeline", "Pipeline"),
    "QuestionSlot": ("data", "QuestionSlot"),
    "RequestEncoder": ("data", "RequestEncoder"),
    "TaskBatchSampler": ("data", "TaskBatchSampler"),
    "WordPieceTokenizer": ("tokenizer", "WordPieceTokenizer"),
    "answer": ("inference", "answer"),
    "apply_policy": ("policy", "apply_policy"),
    "apply_proto_logits": ("corrections", "apply_proto_logits"),
    "assert_valid": ("validate", "assert_valid"),
    "collate": ("data", "collate"),
    "from_pretrained": ("pipeline", "from_pretrained"),
    "guard_decision": ("guard", "guard_decision"),
    "load_bundle_model": ("quantize", "load_bundle_model"),
    "load_guard": ("guard", "load_guard"),
    "load_guard_calibration": ("guard", "load_guard_calibration"),
    "load_guard_policy": ("guard", "load_guard_policy"),
    "load_policy": ("policy", "load_policy"),
    "load_tokenizer": ("tokenizer", "load_tokenizer"),
    "make_protos": ("corrections", "make_protos"),
    "predict": ("inference", "predict"),
    "predict_numpy": ("numpy_runtime", "predict_numpy"),
    "predict_proba": ("guard", "predict_proba"),
    "read_bundle": ("quantize", "read_bundle"),
    "read_bundle_numpy": ("numpy_runtime", "read_bundle_numpy"),
    "validate_examples": ("validate", "validate_examples"),
    "write_bundle": ("quantize", "write_bundle"),
}

__all__ = sorted(_LAZY)


def __getattr__(name: str):
    target = _LAZY.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    module = importlib.import_module(f".{target[0]}", __name__)
    value = getattr(module, target[1])
    globals()[name] = value
    return value

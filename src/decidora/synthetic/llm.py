"""Local llama.cpp server adapter for synthetic messages.

No model files are downloaded or installed. The adapter only starts an existing
``llama-server`` binary with an existing GGUF file. Paths come from
``DECIDORA_LLAMA_SERVER``, ``DECIDORA_GGUF_MODEL`` or ``DECIDORA_GGUF_DIR``.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ..data import Example
from .templates import APPS, SENTIMENT_LEVELS, URGENCY_LEVELS

MODEL_ENV = "DECIDORA_GGUF_MODEL"
MODEL_DIR_ENV = "DECIDORA_GGUF_DIR"
SERVER_ENV = "DECIDORA_LLAMA_SERVER"


def _env_path(name: str) -> Path | None:
    value = os.environ.get(name)
    return Path(value).expanduser() if value else None


def find_model() -> Path:
    explicit = _env_path(MODEL_ENV)
    if explicit is not None:
        if not explicit.is_file():
            raise FileNotFoundError(f"{MODEL_ENV} does not point to a file: {explicit}")
        return explicit

    root = _env_path(MODEL_DIR_ENV)
    if root is None:
        raise FileNotFoundError(
            f"no GGUF configured: set {MODEL_ENV} to a .gguf file or {MODEL_DIR_ENV} to a directory"
        )
    if not root.is_dir():
        raise FileNotFoundError(f"{MODEL_DIR_ENV} does not point to a directory: {root}")

    candidates = sorted(
        (
            path
            for path in root.rglob("*.gguf")
            if "mmproj" not in path.name.lower() and path.stat().st_size > 100 * 1024 * 1024
        ),
        key=lambda path: path.stat().st_size,
    )
    if not candidates:
        raise FileNotFoundError(f"no text GGUF found under {root}")
    return candidates[0]


def find_server() -> Path:
    explicit = _env_path(SERVER_ENV)
    if explicit is not None:
        if not explicit.is_file():
            raise FileNotFoundError(f"{SERVER_ENV} does not point to a file: {explicit}")
        return explicit

    found = shutil.which("llama-server")
    if not found:
        raise FileNotFoundError(
            f"llama-server not found: set {SERVER_ENV} or add llama-server to PATH"
        )
    return Path(found)


class LlamaServer:
    """Start an existing llama-server and call its completion endpoint."""

    def __init__(
        self,
        model: str | Path | None = None,
        server: str | Path | None = None,
        port: int = 11435,
        context: int = 2048,
        parallel: int = 4,
        gpu_layers: int = 99,
        timeout: float = 180.0,
    ) -> None:
        self.model = Path(model) if model else find_model()
        self.server = Path(server) if server else find_server()
        self.port = port
        self.context = context
        self.parallel = parallel
        self.gpu_layers = gpu_layers
        self.timeout = timeout
        self.process: subprocess.Popen | None = None

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def __enter__(self) -> "LlamaServer":
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def start(self) -> None:
        if self.process is not None:
            return
        command = [
            str(self.server),
            "-m",
            str(self.model),
            "--host",
            "127.0.0.1",
            "--port",
            str(self.port),
            "-c",
            str(self.context),
            "-np",
            str(self.parallel),
            "-ngl",
            str(self.gpu_layers),
            "--no-webui",
            "--log-disable",
        ]
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        self.process = subprocess.Popen(
            command,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=creationflags,
        )
        deadline = time.time() + self.timeout
        while time.time() < deadline:
            if self.process.poll() is not None:
                raise RuntimeError(f"llama-server exited with {self.process.returncode}")
            try:
                with urllib.request.urlopen(self.base_url + "/health", timeout=2) as response:
                    if response.status == 200:
                        return
            except (urllib.error.URLError, TimeoutError):
                time.sleep(0.5)
        raise TimeoutError("llama-server did not become ready")

    def close(self) -> None:
        if self.process is None:
            return
        self.process.terminate()
        try:
            self.process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait(timeout=10)
        self.process = None

    def generate(self, prompt: str, n_predict: int = 64, temperature: float = 0.8) -> str:
        payload = json.dumps(
            {
                "messages": [
                    {
                        "role": "system",
                        "content": "Return only the requested message. No explanation, no quotes, no markdown.",
                    },
                    {"role": "user", "content": prompt},
                ],
                "max_tokens": n_predict,
                "temperature": temperature,
                "top_p": 0.9,
                "stop": ["\n", "###"],
            }
        ).encode("utf-8")
        request = urllib.request.Request(
            self.base_url + "/v1/chat/completions",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            data = json.loads(response.read().decode("utf-8"))
        return str(data["choices"][0]["message"]["content"]).strip()

    def generate_many(self, prompts: list[str], workers: int = 4) -> list[str]:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(self.generate, prompts))


def _clean(text: str) -> str:
    text = text.strip().strip('"').strip("'")
    for prefix in ("Message:", "SMS:", "Text:", "Here is a message:", "Sure, here is"):
        if text.lower().startswith(prefix.lower()):
            text = text[len(prefix) :].strip()
    return text.replace("\n", " ").strip()


def _valid(text: str, max_chars: int = 383) -> bool:
    if not 8 <= len(text) <= max_chars:
        return False
    bad = ("i can't", "i cannot", "as an ai", "sorry", "here's a", "here is a", "explanation")
    return not any(phrase in text.lower() for phrase in bad)


def _prompts() -> list[tuple[str, str, str, list[str], int | None]]:
    prompts: list[tuple[str, str, str, list[str], int | None]] = []

    for app in APPS:
        prompts.append(
            (
                f"Write one short English SMS message that belongs to the {app} app. "
                "Return only the message.",
                "choice",
                "Which app should handle this?",
                APPS,
                APPS.index(app),
            )
        )
    for label, question, category in (
        (1, "This message is spam.", "spam"),
        (0, "This message is spam.", "normal personal or work message"),
        (1, "This message is urgent.", "urgent message"),
        (0, "This message is urgent.", "calm message with no deadline"),
        (1, "This message needs a reply.", "message that asks for a reply"),
        (0, "This message needs a reply.", "message that needs no reply"),
    ):
        prompts.append(
            (
                f"Write one short English message that is a {category}. Return only the message.",
                "noul",
                question,
                [],
                label,
            )
        )
    for index, level in enumerate(SENTIMENT_LEVELS):
        prompts.append(
            (
                f"Write one short English message with a {level} tone. Return only the message.",
                "score",
                "How positive is the tone?",
                SENTIMENT_LEVELS,
                index,
            )
        )
    for index, level in enumerate(URGENCY_LEVELS):
        prompts.append(
            (
                f"Write one short English message with {level} urgency. Return only the message.",
                "score",
                "How urgent is this?",
                URGENCY_LEVELS,
                index,
            )
        )
    return prompts


def generate_examples(
    server: LlamaServer,
    count: int,
    seed: int = 0,
    workers: int = 4,
    max_chars: int = 383,
) -> list[Example]:
    """Generate up to ``count`` messages, cycling through label categories."""

    prompts = _prompts()
    generated: list[Example] = []
    index = 0
    while len(generated) < count:
        prompt, task, question, options, label = prompts[index % len(prompts)]
        index += 1
        text = _clean(server.generate(prompt))
        if not _valid(text, max_chars=max_chars):
            continue
        generated.append(Example(text, task, question, options, label))
        if index > count * 20:
            break
    return generated

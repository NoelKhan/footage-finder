"""Model back ends: Whisper transcripts, vision captions and text embeddings.

Live providers call faster-whisper and a local Ollama. Fixture providers replay JSON recorded
from those live runs, so CI and tests need no model at all. Every provider is a small object
with one method, so tests can pass stubs.
"""

from __future__ import annotations

import base64
import json
import os
import urllib.error
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

DEFAULT_OLLAMA = os.environ.get("OLLAMA_HOST_URL", "http://127.0.0.1:11434")
# Small vision models follow short prompts best: moondream answers a long structured prompt
# with empty strings or bounding boxes, but "Describe this image." with rich, usable prose.
CAPTION_PROMPT = "Describe this image."
PROMPT_VERSION = "p2"


class ProviderError(Exception):
    pass


# ---- Ollama (standard library HTTP; vendored from local-repo-assistant's client)


class Ollama:
    def __init__(self, base_url: str = DEFAULT_OLLAMA, timeout: float = 300):
        if not base_url.startswith(("http://", "https://")):
            raise ProviderError("Ollama URL must be http(s), got %r" % base_url)
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _call(self, method: str, path: str, body: Optional[dict] = None, timeout: Optional[float] = None) -> dict:
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(
            self.base_url + path, data=data, method=method, headers={"Content-Type": "application/json"}
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout or self.timeout) as resp:  # nosec B310
                return json.load(resp)
        except urllib.error.HTTPError as e:
            raise ProviderError("Ollama %s on %s: %s" % (e.code, path, e.read().decode(errors="replace")[:200])) from e
        except (urllib.error.URLError, OSError, ValueError) as e:
            raise ProviderError("Ollama unreachable at %s: %s" % (self.base_url, e)) from e

    def available(self) -> bool:
        try:
            self._call("GET", "/api/version", timeout=3)
            return True
        except ProviderError:
            return False

    def has_model(self, model: str) -> bool:
        names = [m["name"] for m in self._call("GET", "/api/tags", timeout=10).get("models", [])]
        return model in names or (":" not in model and model + ":latest" in names)


def tidy_caption(text: str) -> str:
    """One line, cut back to the last full sentence when the token limit stopped it mid-way."""
    text = " ".join(text.split())
    for lead in ("The image depicts ", "The image presents ", "The image features ", "The image shows "):
        if text.startswith(lead):
            text = text[len(lead)].upper() + text[len(lead) + 1 :]
            break
    if text and text[-1] not in '.!?"' and "." in text:
        text = text[: text.rindex(".") + 1]
    return text


class OllamaCaptioner:
    def __init__(self, model: str = "moondream", client: Optional[Ollama] = None, prompt: str = CAPTION_PROMPT):
        self.model, self.client, self.prompt = model, client or Ollama(), prompt
        self.name = "ollama:%s:%s" % (model, PROMPT_VERSION if prompt == CAPTION_PROMPT else "custom")

    def caption(self, image: Path, key: str = "") -> str:
        img = base64.b64encode(Path(image).read_bytes()).decode()
        body = {
            "model": self.model,
            "prompt": self.prompt,
            "images": [img],
            "stream": False,
            "options": {"temperature": 0, "seed": 7, "num_predict": 120},
        }
        return tidy_caption(self.client._call("POST", "/api/generate", body).get("response", ""))


class OllamaEmbedder:
    """nomic-embed-text wants task prefixes; other models get the raw text."""

    def __init__(self, model: str = "nomic-embed-text", client: Optional[Ollama] = None):
        self.model, self.client = model, client or Ollama()
        self.name = model
        self.prefix = "nomic" in model

    def prepare(self, text: str, kind: str) -> str:
        if not self.prefix:
            return text
        return ("search_query: " if kind == "query" else "search_document: ") + text

    def embed(self, texts: Sequence[str], kind: str = "document") -> List[List[float]]:
        out: List[List[float]] = []
        for i in range(0, len(texts), 32):
            batch = [self.prepare(t, kind) for t in texts[i : i + 32]]
            vecs = self.client._call("POST", "/api/embed", {"model": self.model, "input": batch}).get("embeddings")
            if not isinstance(vecs, list) or len(vecs) != len(batch):
                raise ProviderError("Ollama returned no embeddings for %s" % self.model)
            out.extend(vecs)
        return out


def decode_audio(path: Path, rate: int = 16000) -> np.ndarray:
    """Mono float32 PCM via ffmpeg (avoids faster-whisper's PyAV pin)."""
    import subprocess

    from .media import ffmpeg_bin

    out = subprocess.run(
        [
            ffmpeg_bin(),
            "-v",
            "error",
            "-i",
            str(path),
            "-map",
            "0:a:0",
            "-ac",
            "1",
            "-ar",
            str(rate),
            "-f",
            "f32le",
            "-",
        ],
        capture_output=True,
    )
    if out.returncode != 0:
        raise ProviderError("could not decode audio from %s: %s" % (path, out.stderr.decode(errors="replace")[-200:]))
    return np.frombuffer(out.stdout, np.float32).copy()


class WhisperTranscriber:
    """faster-whisper on CPU with int8 weights; the model downloads once into models_dir."""

    def __init__(self, model: str = "base", models_dir: Optional[Path] = None, language: Optional[str] = None):
        self.model_name, self.models_dir, self.language = model, models_dir, language
        self.name = "faster-whisper:%s" % model
        self._model = None

    def _load(self):
        if self._model is None:
            try:
                from faster_whisper import WhisperModel
            except ImportError as e:  # pragma: no cover - depends on the optional extra
                raise ProviderError("faster-whisper is not installed: pip install faster-whisper") from e
            root = str(self.models_dir) if self.models_dir else None
            self._model = WhisperModel(self.model_name, device="cpu", compute_type="int8", download_root=root)
        return self._model

    def transcribe(self, path: Path, key: str = "") -> List[dict]:
        audio = decode_audio(path)
        if audio.size == 0:
            return []
        segments, _info = self._load().transcribe(
            audio, language=self.language, vad_filter=True, beam_size=5, condition_on_previous_text=False
        )
        return [
            {"start": round(s.start, 2), "end": round(s.end, 2), "text": s.text.strip()}
            for s in segments
            if s.text.strip()
        ]


# ---- fixtures: replay what the live providers produced on the synthetic sample


class FixtureTranscriber:
    def __init__(self, path: Path):
        self.data: Dict[str, List[dict]] = json.loads(Path(path).read_text())
        self.name = "fixture"

    def transcribe(self, path: Path, key: str = "") -> List[dict]:
        if key not in self.data:
            raise ProviderError("no fixture transcript for %s" % key)
        return self.data[key]


class FixtureCaptioner:
    def __init__(self, path: Path):
        self.data: Dict[str, str] = json.loads(Path(path).read_text())
        self.name = "fixture"

    def caption(self, image: Path, key: str = "") -> str:
        if key not in self.data:
            raise ProviderError("no fixture caption for %s" % key)
        return self.data[key]


def pack(vec: Sequence[float]) -> str:
    return base64.b64encode(np.asarray(vec, np.float16).tobytes()).decode()


def unpack(text: str) -> List[float]:
    return np.frombuffer(base64.b64decode(text), np.float16).astype(np.float32).tolist()


class FixtureEmbedder:
    """Looks vectors up by exact text; recorded as float16 to keep the fixture small."""

    def __init__(self, path: Path, model: str = "nomic-embed-text"):
        raw = json.loads(Path(path).read_text())
        self.model = raw.get("model", model)
        self.name = self.model
        self.vectors = raw["vectors"]  # {kind: {text: b64}}

    def embed(self, texts: Sequence[str], kind: str = "document") -> List[List[float]]:
        table = self.vectors.get(kind, {})
        missing = [t for t in texts if t not in table]
        if missing:
            raise ProviderError(
                "no fixture embedding for %d %s text(s), e.g. %r" % (len(missing), kind, missing[0][:60])
            )
        return [unpack(table[t]) for t in texts]


class RecordingEmbedder:
    """Wraps a live embedder and keeps every text and vector, for writing a fixture."""

    def __init__(self, inner):
        self.inner, self.name = inner, inner.name
        self.seen: Dict[str, Dict[str, List[float]]] = {}

    def embed(self, texts: Sequence[str], kind: str = "document") -> List[List[float]]:
        vecs = self.inner.embed(texts, kind)
        self.seen.setdefault(kind, {}).update(zip(texts, vecs))
        return vecs

    def dump(self, path: Path, merge: bool = True) -> None:
        out = {"model": self.name, "vectors": {}}
        if merge and Path(path).exists():
            out = json.loads(Path(path).read_text())
        for kind, table in self.seen.items():
            out["vectors"].setdefault(kind, {}).update({t: pack(v) for t, v in table.items()})
        for kind in out["vectors"]:
            out["vectors"][kind] = dict(sorted(out["vectors"][kind].items()))
        Path(path).write_text(json.dumps(out, indent=0, sort_keys=True) + "\n")

"""Local embeddings through FastEmbed (ONNX on CPU, no API key, no per-call cost)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from fastembed import TextEmbedding
from langchain_core.embeddings import Embeddings


@dataclass(frozen=True)
class EmbeddingPreset:
    key: str
    model_name: str
    dim: int
    max_tokens: int
    query_prefix: str = ""
    doc_prefix: str = ""
    license: str = ""


PRESETS: dict[str, EmbeddingPreset] = {
    "minilm": EmbeddingPreset(
        key="minilm",
        model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        dim=384,
        max_tokens=128,
        license="apache-2.0",
    ),
    "gemma": EmbeddingPreset(
        key="gemma",
        model_name="google/embeddinggemma-300m",
        dim=768,
        max_tokens=2048,
        query_prefix="task: search result | query: ",
        doc_prefix="title: none | text: ",
        license="gemma",
    ),
}

DEFAULT_PRESET = "gemma"


def get_preset(key: str | None = None) -> EmbeddingPreset:
    key = key or os.getenv("APRAG_EMBED", DEFAULT_PRESET)
    try:
        return PRESETS[key]
    except KeyError as exc:
        raise ValueError(f"unknown embedding preset {key!r}; choose one of {sorted(PRESETS)}") from exc


def _cache_dir() -> str:
    path = os.getenv("FASTEMBED_CACHE_PATH") or str(Path.home() / ".cache" / "fastembed")
    Path(path).mkdir(parents=True, exist_ok=True)
    return path


class FastEmbedEmbeddings(Embeddings):
    """LangChain ``Embeddings`` over a FastEmbed model, applying the model's own prefixes."""

    def __init__(self, preset: EmbeddingPreset | str | None = None) -> None:
        self.preset = preset if isinstance(preset, EmbeddingPreset) else get_preset(preset)
        self._model = TextEmbedding(model_name=self.preset.model_name, cache_dir=_cache_dir())

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        prefixed = [self.preset.doc_prefix + t for t in texts]
        return [vec.tolist() for vec in self._model.embed(prefixed)]

    def embed_query(self, text: str) -> list[float]:
        return next(iter(self._model.embed([self.preset.query_prefix + text]))).tolist()

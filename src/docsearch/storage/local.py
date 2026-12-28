import hashlib
import json
import os
import shutil
import tempfile
from collections.abc import Iterable
from pathlib import Path
from typing import Any, cast

import numpy as np

from docsearch.config import CHUNKING_VERSION, IndexConfig
from docsearch.embeddings.base import EmbeddingProvider
from docsearch.exceptions import (
    CorruptIndexError,
    IncompatibleIndexError,
    IndexNotFoundError,
)
from docsearch.schemas import Chunk, IndexingSummary

FORMAT_VERSION = 1


class LocalIndex:
    def __init__(self, index_dir: Path) -> None:
        self.index_dir = index_dir
        self.cache_dir = index_dir / "cache"
        self.manifest_path = index_dir / "manifest.json"
        self.chunks_path = index_dir / "chunks.json"
        self.embeddings_path = index_dir / "embeddings.npy"

    def manifest_compatible(self, config: IndexConfig) -> bool:
        if not self.manifest_path.exists():
            return False
        try:
            manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False
        return (
            manifest.get("format_version") == FORMAT_VERSION
            and manifest.get("model_name") == config.model_name
            and manifest.get("chunking")
            == {
                "chunk_chars": config.chunk_chars,
                "chunk_overlap_chars": config.chunk_overlap_chars,
                "max_tokens": config.max_tokens,
                "chunking_version": CHUNKING_VERSION,
            }
            and manifest.get("normalized") is True
            and manifest.get("dtype") == "float32"
        )

    def load(self) -> tuple[list[Chunk], np.ndarray[Any, Any]]:
        if not self.manifest_path.exists():
            raise IndexNotFoundError(f"Index does not exist: {self.manifest_path}")
        try:
            manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            chunk_rows = json.loads(self.chunks_path.read_text(encoding="utf-8"))
            embeddings = cast(
                np.ndarray[Any, Any],
                np.load(self.embeddings_path, allow_pickle=False),
            )
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            raise CorruptIndexError(f"Unable to load index: {exc}") from exc

        if manifest.get("format_version") != FORMAT_VERSION:
            raise IncompatibleIndexError("The index format version is incompatible")
        if manifest.get("normalized") is not True or manifest.get("dtype") != "float32":
            raise IncompatibleIndexError("The index is not normalized float32 data")

        chunks = [
            Chunk(
                id=str(row["id"]),
                document_path=str(row["document_path"]),
                heading=row.get("heading"),
                text=str(row["text"]),
            )
            for row in chunk_rows
        ]
        if embeddings.ndim != 2 or embeddings.shape[0] != len(chunks):
            raise CorruptIndexError("Embeddings and chunk metadata have incompatible lengths")
        if embeddings.dtype != np.float32:
            raise CorruptIndexError("Embeddings are not float32")
        if embeddings.shape[1] != manifest.get("dimension"):
            raise CorruptIndexError("Embedding dimension does not match the manifest")

        return chunks, embeddings

    def load_for_config(
        self, config: IndexConfig
    ) -> tuple[list[Chunk], np.ndarray[Any, Any], dict[str, object]]:
        if not self.manifest_path.exists():
            raise IndexNotFoundError(f"Index does not exist: {self.manifest_path}")
        if not self.manifest_compatible(config):
            raise IncompatibleIndexError(
                "The index uses an incompatible format, model, or chunking configuration"
            )
        chunks, embeddings = self.load()
        manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        return chunks, embeddings, manifest

    def _cache_key(self, chunk: Chunk, provider: EmbeddingProvider, config: IndexConfig) -> str:
        payload = json.dumps(
            {
                "text": chunk.text,
                "model_name": provider.model_name,
                "model_revision": provider.model_revision,
                "dimension": provider.dimension,
                "chunking": {
                    "chunk_chars": config.chunk_chars,
                    "chunk_overlap_chars": config.chunk_overlap_chars,
                    "max_tokens": config.max_tokens,
                    "chunking_version": CHUNKING_VERSION,
                },
            },
            ensure_ascii=False,
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _read_cached(
        self,
        key: str,
        dimension: int,
    ) -> np.ndarray[Any, Any] | None:
        path = self.cache_dir / f"{key}.npy"
        if not path.exists():
            return None
        try:
            embedding = cast(
                np.ndarray[Any, Any],
                np.load(path, allow_pickle=False),
            )
        except (OSError, ValueError):
            return None
        if embedding.shape != (dimension,) or embedding.dtype != np.float32:
            return None
        return embedding

    def write(
        self,
        chunks: Iterable[Chunk],
        provider: EmbeddingProvider,
        config: IndexConfig,
    ) -> tuple[list[Chunk], np.ndarray[Any, Any], IndexingSummary]:
        chunk_list = list(chunks)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        previous_ids: set[str] = set()
        if self.manifest_path.exists():
            previous_chunks, _ = self.load()
            previous_ids = {chunk.id for chunk in previous_chunks}

        missing_chunks: list[Chunk] = []
        missing_keys: list[str] = []
        embeddings_by_key: dict[str, np.ndarray[Any, Any]] = {}
        embedding_keys: list[str] = []
        reused_count = 0

        for chunk in chunk_list:
            key = self._cache_key(chunk, provider, config)
            embedding_keys.append(key)
            if key in embeddings_by_key:
                reused_count += 1
                continue
            cached = self._read_cached(key, provider.dimension)
            if cached is not None:
                embeddings_by_key[key] = cached
                reused_count += 1
            else:
                missing_chunks.append(chunk)
                missing_keys.append(key)

        computed_count = len(missing_chunks)
        if missing_chunks:
            raw = provider.encode(
                [chunk.text for chunk in missing_chunks],
                batch_size=config.batch_size,
            )
            generated = np.asarray(raw, dtype=np.float32)
            if generated.shape != (len(missing_chunks), provider.dimension):
                raise CorruptIndexError("Embedding provider returned an invalid matrix shape")
            norms = np.linalg.norm(generated, axis=1, keepdims=True)
            norms[norms == 0] = 1
            generated = generated / norms
            for key, vector in zip(missing_keys, generated, strict=True):
                vector32 = np.asarray(vector, dtype=np.float32)
                embeddings_by_key[key] = vector32
                np.save(self.cache_dir / f"{key}.npy", vector32)

        matrix = (
            np.vstack([embeddings_by_key[key] for key in embedding_keys]).astype(
                np.float32,
                copy=False,
            )
            if chunk_list
            else np.empty((0, provider.dimension), dtype=np.float32)
        )
        current_ids = {chunk.id for chunk in chunk_list}
        summary = IndexingSummary(
            documents_read=0,
            total_chunks=len(chunk_list),
            reused_embeddings=reused_count,
            computed_embeddings=computed_count,
            removed_chunks=len(previous_ids - current_ids),
        )

        temp_dir = Path(tempfile.mkdtemp(prefix=".docsearch-", dir=self.index_dir))
        try:
            np.save(temp_dir / "embeddings.npy", matrix)
            chunk_rows = [
                {
                    "id": chunk.id,
                    "document_path": chunk.document_path,
                    "heading": chunk.heading,
                    "text": chunk.text,
                }
                for chunk in chunk_list
            ]
            (temp_dir / "chunks.json").write_text(
                json.dumps(chunk_rows, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            manifest = {
                "format_version": FORMAT_VERSION,
                "model_name": provider.model_name,
                "model_revision": provider.model_revision,
                "dimension": provider.dimension,
                "chunking": {
                    "chunk_chars": config.chunk_chars,
                    "chunk_overlap_chars": config.chunk_overlap_chars,
                    "max_tokens": config.max_tokens,
                    "chunking_version": CHUNKING_VERSION,
                },
                "normalized": True,
                "dtype": "float32",
            }
            (temp_dir / "manifest.json").write_text(
                json.dumps(manifest, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

            np.load(temp_dir / "embeddings.npy", allow_pickle=False)
            json.loads((temp_dir / "chunks.json").read_text(encoding="utf-8"))
            json.loads((temp_dir / "manifest.json").read_text(encoding="utf-8"))

            for name in ("embeddings.npy", "chunks.json", "manifest.json"):
                destination = self.index_dir / name
                os.replace(temp_dir / name, destination)
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)

        return chunk_list, matrix, summary

from pathlib import Path
from typing import Any

import numpy as np

from docsearch.config import IndexConfig
from docsearch.embeddings.base import EmbeddingProvider
from docsearch.exceptions import EmptyQueryError
from docsearch.schemas import Chunk, SearchResult
from docsearch.storage.local import LocalIndex


class SearchService:
    def __init__(
        self,
        index_dir: Path,
        provider: EmbeddingProvider,
        chunks: list[Chunk],
        embeddings: np.ndarray[Any, Any],
    ) -> None:
        self.index_dir = index_dir
        self.provider = provider
        self.chunks = chunks
        self.embeddings = embeddings

    @classmethod
    def open(
        cls,
        index_dir: Path,
        provider: EmbeddingProvider,
        config: IndexConfig,
    ) -> "SearchService":
        chunks, embeddings, _ = LocalIndex(index_dir).load_for_config(config)
        return cls(index_dir, provider, chunks, embeddings)

    def search(self, query: str, top_k: int = 5) -> list[SearchResult]:
        if not query.strip():
            raise EmptyQueryError("Query cannot be empty")
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero")
        if not self.chunks:
            return []

        query_embedding = np.asarray(
            self.provider.encode([query], batch_size=1),
            dtype=np.float32,
        )[0]
        norm = np.linalg.norm(query_embedding)
        if norm != 0:
            query_embedding = query_embedding / norm

        scores = self.embeddings @ query_embedding
        count = min(top_k, len(self.chunks))
        indices = np.argsort(-scores, kind="stable")[:count]
        return [
            SearchResult(
                chunk_id=self.chunks[int(index)].id,
                document_path=self.chunks[int(index)].document_path,
                heading=self.chunks[int(index)].heading,
                text=self.chunks[int(index)].text,
                score=float(scores[int(index)]),
            )
            for index in indices
        ]

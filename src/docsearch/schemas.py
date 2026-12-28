from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    id: str
    document_path: str
    heading: str | None
    text: str


@dataclass(frozen=True)
class SearchResult:
    chunk_id: str
    document_path: str
    heading: str | None
    text: str
    score: float


@dataclass(frozen=True)
class IndexingSummary:
    documents_read: int
    total_chunks: int
    reused_embeddings: int
    computed_embeddings: int
    removed_chunks: int

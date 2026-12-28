from pathlib import Path

from docsearch.config import IndexConfig
from docsearch.embeddings.base import EmbeddingProvider
from docsearch.ingestion.chunking import chunk_markdown
from docsearch.ingestion.markdown import read_markdown_tree
from docsearch.schemas import Chunk, IndexingSummary
from docsearch.storage.local import LocalIndex


def index_folder(
    source_dir: Path,
    index_dir: Path,
    provider: EmbeddingProvider,
    config: IndexConfig,
) -> IndexingSummary:
    chunks: list[Chunk] = []
    documents_read = 0
    for relative_path, markdown in read_markdown_tree(source_dir):
        documents_read += 1
        chunks.extend(chunk_markdown(relative_path, markdown, config))

    _, _, write_summary = LocalIndex(index_dir).write(chunks, provider, config)
    return IndexingSummary(
        documents_read=documents_read,
        total_chunks=write_summary.total_chunks,
        reused_embeddings=write_summary.reused_embeddings,
        computed_embeddings=write_summary.computed_embeddings,
        removed_chunks=write_summary.removed_chunks,
    )

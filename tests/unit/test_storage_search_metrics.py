from pathlib import Path

import numpy as np
import pytest

from docsearch.config import IndexConfig
from docsearch.evaluation.metrics import mean_reciprocal_rank_at_k, recall_at_k
from docsearch.exceptions import IndexNotFoundError
from docsearch.schemas import Chunk
from docsearch.services.search import SearchService
from docsearch.storage.local import LocalIndex


def test_persist_and_reload(tmp_path: Path, fake_provider) -> None:
    config = IndexConfig(model_name=fake_provider.model_name)
    chunks = [Chunk("a", "a.md", "A", "python markdown"), Chunk("b", "b.md", None, "entorno")]
    index = LocalIndex(tmp_path)
    index.write(chunks, fake_provider, config)
    loaded_chunks, embeddings = index.load()
    assert loaded_chunks == chunks
    assert embeddings.dtype == np.float32
    assert embeddings.shape == (2, 4)
    assert np.allclose(np.linalg.norm(embeddings, axis=1), 1.0)


def test_incremental_update_removes_deleted_chunk(tmp_path: Path, fake_provider) -> None:
    config = IndexConfig(model_name=fake_provider.model_name)
    index = LocalIndex(tmp_path)
    original = [Chunk("a", "a.md", None, "python"), Chunk("b", "b.md", None, "markdown")]
    index.write(original, fake_provider, config)
    updated = [Chunk("a", "a.md", None, "python")]
    index.write(updated, fake_provider, config)
    chunks, embeddings = index.load()
    assert chunks == updated
    assert embeddings.shape[0] == 1


def test_empty_index(tmp_path: Path, fake_provider) -> None:
    config = IndexConfig(model_name=fake_provider.model_name)
    index = LocalIndex(tmp_path)
    index.write([], fake_provider, config)
    chunks, embeddings = index.load()
    assert chunks == []
    assert embeddings.shape == (0, 4)


def test_missing_index(tmp_path: Path) -> None:
    with pytest.raises(IndexNotFoundError):
        LocalIndex(tmp_path).load()


def test_old_fragmentation_version_is_incompatible(tmp_path: Path, fake_provider) -> None:
    config = IndexConfig(model_name=fake_provider.model_name)
    index = LocalIndex(tmp_path)
    index.write([Chunk("a", "a.md", None, "python")], fake_provider, config)
    manifest = index.manifest_path.read_text(encoding="utf-8").replace(
        '"chunking_version": 2',
        '"chunking_version": 1',
    )
    index.manifest_path.write_text(manifest, encoding="utf-8")
    assert not index.manifest_compatible(config)


def test_search_ranking(fake_provider) -> None:
    chunks = [Chunk("a", "a.md", None, "python"), Chunk("b", "b.md", None, "entorno")]
    embeddings = fake_provider.encode([chunk.text for chunk in chunks])
    service = SearchService(Path(".docsearch"), fake_provider, chunks, embeddings)
    results = service.search("python", top_k=1)
    assert results[0].chunk_id == "a"


def test_metrics_calculated_by_hand() -> None:
    assert recall_at_k({"a", "b"}, ["a", "x", "b"], 3) == 1.0
    assert recall_at_k({"a", "b"}, ["a"], 1) == 0.5
    assert mean_reciprocal_rank_at_k({"b"}, ["a", "b"], 5) == 0.5
    assert mean_reciprocal_rank_at_k({"x"}, ["a", "b"], 5) == 0.0

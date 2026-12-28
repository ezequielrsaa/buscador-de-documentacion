import hashlib
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

import docsearch.cli as cli
from docsearch.config import DEFAULT_MODEL_NAME, IndexConfig
from docsearch.schemas import IndexingSummary
from docsearch.services.indexing import index_folder
from docsearch.services.search import SearchService


class RecordingEmbeddingProvider:
    model_revision = "recording-revision"
    dimension = 4

    def __init__(self, model_name: str = DEFAULT_MODEL_NAME) -> None:
        self.model_name = model_name
        self.calls: list[list[str]] = []

    def encode(self, texts: list[str], batch_size: int = 8) -> np.ndarray:
        self.calls.append(list(texts))
        vectors = []
        for text in texts:
            digest = hashlib.sha256(text.encode("utf-8")).digest()
            vectors.append([float(digest[index]) + 1.0 for index in range(self.dimension)])
        return np.asarray(vectors, dtype=np.float32)


def _write_document(corpus: Path, name: str, text: str) -> None:
    corpus.mkdir(parents=True, exist_ok=True)
    (corpus / name).write_text(text, encoding="utf-8")


def test_first_index_generates_each_fragment_once(tmp_path: Path) -> None:
    corpus = tmp_path / "temporary-corpus"
    index_dir = tmp_path / "index"
    _write_document(corpus, "alpha.md", "# Alpha\nAlpha content.")
    _write_document(corpus, "beta.md", "# Beta\nBeta content.")
    provider = RecordingEmbeddingProvider()

    summary = index_folder(corpus, index_dir, provider, IndexConfig())

    assert summary == IndexingSummary(2, 2, 0, 2, 0)
    assert sum(len(call) for call in provider.calls) == 2


def test_unchanged_second_index_reuses_every_embedding(tmp_path: Path) -> None:
    corpus = tmp_path / "temporary-corpus"
    index_dir = tmp_path / "index"
    _write_document(corpus, "alpha.md", "# Alpha\nAlpha content.")
    _write_document(corpus, "beta.md", "# Beta\nBeta content.")
    provider = RecordingEmbeddingProvider()
    config = IndexConfig()
    index_folder(corpus, index_dir, provider, config)
    provider.calls.clear()

    summary = index_folder(corpus, index_dir, provider, config)

    assert summary == IndexingSummary(2, 2, 2, 0, 0)
    assert provider.calls == []


def test_changed_document_recomputes_only_changed_fragment(tmp_path: Path) -> None:
    corpus = tmp_path / "temporary-corpus"
    index_dir = tmp_path / "index"
    _write_document(corpus, "alpha.md", "# Alpha\nOriginal alpha body.")
    _write_document(corpus, "beta.md", "# Beta\nUnchanged beta body.")
    provider = RecordingEmbeddingProvider()
    config = IndexConfig()
    index_folder(corpus, index_dir, provider, config)
    provider.calls.clear()
    _write_document(corpus, "alpha.md", "# Alpha\nUpdated alpha body.")

    summary = index_folder(corpus, index_dir, provider, config)

    assert summary == IndexingSummary(2, 2, 1, 1, 0)
    assert len(provider.calls) == 1
    assert provider.calls[0] == ["Alpha\n\nUpdated alpha body."]


def test_added_and_removed_documents_update_index(tmp_path: Path) -> None:
    corpus = tmp_path / "temporary-corpus"
    index_dir = tmp_path / "index"
    _write_document(corpus, "alpha.md", "# Alpha\nAlpha content.")
    _write_document(corpus, "beta.md", "# Beta\nBeta content.")
    provider = RecordingEmbeddingProvider()
    config = IndexConfig()
    index_folder(corpus, index_dir, provider, config)
    provider.calls.clear()

    _write_document(corpus, "gamma.md", "# Gamma\nGamma content.")
    added = index_folder(corpus, index_dir, provider, config)
    assert added == IndexingSummary(3, 3, 2, 1, 0)
    assert len(provider.calls) == 1
    assert provider.calls[0] == ["Gamma\n\nGamma content."]

    (corpus / "beta.md").unlink()
    provider.calls.clear()
    removed = index_folder(corpus, index_dir, provider, config)
    assert removed == IndexingSummary(2, 2, 2, 0, 1)
    assert provider.calls == []
    assert {
        chunk.document_path for chunk in SearchService.open(index_dir, provider, config).chunks
    } == {
        "alpha.md",
        "gamma.md",
    }


@pytest.mark.parametrize("incompatible_change", ["model", "chunking"])
def test_incompatible_model_or_chunking_recomputes_cache(
    tmp_path: Path,
    incompatible_change: str,
) -> None:
    corpus = tmp_path / "temporary-corpus"
    index_dir = tmp_path / "index"
    _write_document(corpus, "alpha.md", "# Alpha\nAlpha content.")
    old_provider = RecordingEmbeddingProvider("fake-model-v1")
    old_config = IndexConfig(model_name=old_provider.model_name)
    index_folder(corpus, index_dir, old_provider, old_config)

    if incompatible_change == "model":
        new_provider = RecordingEmbeddingProvider("fake-model-v2")
        new_config = IndexConfig(model_name=new_provider.model_name)
    else:
        new_provider = old_provider
        new_config = IndexConfig(
            model_name=old_provider.model_name,
            chunk_chars=1700,
            chunk_overlap_chars=150,
        )
    new_provider.calls.clear()

    summary = index_folder(corpus, index_dir, new_provider, new_config)

    assert summary.reused_embeddings == 0
    assert summary.computed_embeddings == summary.total_chunks == 1
    assert sum(len(call) for call in new_provider.calls) == 1


def test_reloading_index_preserves_search_results_and_metadata(tmp_path: Path) -> None:
    corpus = tmp_path / "temporary-corpus"
    index_dir = tmp_path / "index"
    _write_document(corpus, "guide.md", "# Guide\n## Setup\nKeep the local setting.")
    provider = RecordingEmbeddingProvider()
    config = IndexConfig()
    index_folder(corpus, index_dir, provider, config)
    chunk_text = SearchService.open(index_dir, provider, config).chunks[0].text

    first_result = SearchService.open(index_dir, provider, config).search(chunk_text, top_k=1)[0]
    reloaded_service = SearchService.open(index_dir, provider, config)
    second_result = reloaded_service.search(chunk_text, top_k=1)[0]

    assert second_result == first_result
    assert second_result.document_path == "guide.md"
    assert second_result.heading == "Guide > Setup"


def test_cli_index_prints_counter_definitions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    corpus = tmp_path / "temporary-corpus"
    index_dir = tmp_path / "index"
    _write_document(corpus, "alpha.md", "# Alpha\nAlpha content.")
    provider = RecordingEmbeddingProvider()
    monkeypatch.setattr(
        cli,
        "SentenceTransformerProvider",
        lambda model_name, device: provider,
    )

    result = CliRunner().invoke(
        cli.app,
        ["index", str(corpus), "--index-dir", str(index_dir)],
    )

    assert result.exit_code == 0
    assert "Documentos leídos: 1" in result.output
    assert "Fragmentos totales: 1" in result.output
    assert "Embeddings reutilizados: 0" in result.output
    assert "Embeddings calculados: 1" in result.output
    assert "Fragmentos retirados del índice: 0" in result.output

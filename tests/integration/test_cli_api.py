import json
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from typer.testing import CliRunner

import docsearch.api as api_module
from docsearch.api import create_app
from docsearch.cli import app
from docsearch.config import IndexConfig
from docsearch.evaluation.runner import run_evaluation, write_evaluation_outputs
from docsearch.schemas import Chunk
from docsearch.storage.local import LocalIndex


class OfflineProvider:
    model_name = "offline-fake"
    model_revision = "v1"
    dimension = 3

    def encode(self, texts: list[str], batch_size: int = 8) -> np.ndarray:
        result = []
        for text in texts:
            result.append([float("python" in text.lower()), float("markdown" in text.lower()), 1.0])
        return np.asarray(result, dtype=np.float32)


def test_cli_missing_index() -> None:
    result = CliRunner().invoke(app, ["search", "python", "--index-dir", "does-not-exist"])
    assert result.exit_code == 1
    assert "Error:" in result.output


def test_api_health_and_search(tmp_path: Path) -> None:
    provider = OfflineProvider()
    config = IndexConfig(model_name=provider.model_name)
    chunks = [Chunk("a", "guia.md", "Python", "python markdown")]
    LocalIndex(tmp_path).write(chunks, provider, config)

    app_instance = create_app(tmp_path, model_name=provider.model_name, provider=provider)
    with TestClient(app_instance) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json() == {"status": "ok"}


def test_api_health_and_model_are_initialized_once(
    tmp_path: Path,
    monkeypatch,
) -> None:
    provider = OfflineProvider()
    config = IndexConfig(model_name=provider.model_name)
    LocalIndex(tmp_path).write(
        [Chunk("a", "guia.md", "Python", "python markdown")],
        provider,
        config,
    )
    constructions: list[tuple[str, str]] = []

    def create_provider(model_name: str, device: str) -> OfflineProvider:
        constructions.append((model_name, device))
        return provider

    monkeypatch.setattr(api_module, "SentenceTransformerProvider", create_provider)
    app_instance = create_app(tmp_path, model_name=provider.model_name)

    with TestClient(app_instance) as client:
        first_health = client.get("/health")
        second_health = client.get("/health")
        search = client.post("/search", json={"query": "python", "top_k": 1})

    assert first_health.status_code == second_health.status_code == 200
    assert first_health.json() == second_health.json() == {"status": "ok"}
    assert search.status_code == 200
    assert len(constructions) == 1
    assert constructions[0] == (provider.model_name, "cpu")


def test_evaluation_persists_per_query_ranks(tmp_path: Path) -> None:
    provider = OfflineProvider()
    chunks = [
        Chunk("a", "guia.md", "Python", "python markdown"),
        Chunk("b", "api.md", "Estado", "servicio online"),
    ]
    embeddings = provider.encode([chunk.text for chunk in chunks])
    from docsearch.services.search import SearchService

    service = SearchService(tmp_path, provider, chunks, embeddings)
    queries_path = tmp_path / "queries.jsonl"
    queries_path.write_text(
        '{"id":"q1","query":"python","relevant_chunk_ids":["a"]}\n',
        encoding="utf-8",
    )
    result = run_evaluation(service, queries_path, top_k=2)
    _, _, detail_path = write_evaluation_outputs(
        result,
        tmp_path / "reports",
        provider.model_name,
        {"chunking_version": 2},
    )
    details = json.loads(detail_path.read_text(encoding="utf-8"))
    assert details[0]["relevant_chunk_ids"] == ["a"]
    assert details[0]["semantic"]["retrieved_chunk_ids"][0] == "a"
    assert details[0]["semantic"]["relevant_ranks"] == {"a": 1}
    assert details[0]["tfidf_baseline"]["relevant_ranks"] == {"a": 1}

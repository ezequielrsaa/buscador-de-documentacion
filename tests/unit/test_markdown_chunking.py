from pathlib import Path

import pytest

from docsearch.config import IndexConfig
from docsearch.exceptions import DocSearchError
from docsearch.ingestion.chunking import chunk_markdown
from docsearch.ingestion.markdown import read_markdown, read_markdown_tree


def test_read_markdown_relative_path(tmp_path: Path) -> None:
    (tmp_path / "guia.md").write_text("# Guia\nTexto", encoding="utf-8")
    relative, text = read_markdown(tmp_path / "guia.md", tmp_path)
    assert relative == "guia.md"
    assert "# Guia" in text


def test_invalid_utf8(tmp_path: Path) -> None:
    (tmp_path / "bad.md").write_bytes(b"\xff")
    with pytest.raises(DocSearchError, match="Invalid UTF-8"):
        read_markdown(tmp_path / "bad.md", tmp_path)


def test_deterministic_markdown_order(tmp_path: Path) -> None:
    (tmp_path / "b.md").write_text("B", encoding="utf-8")
    (tmp_path / "a.md").write_text("A", encoding="utf-8")
    assert [item[0] for item in read_markdown_tree(tmp_path)] == ["a.md", "b.md"]


def test_chunk_heading_and_stable_id() -> None:
    config = IndexConfig(chunk_chars=500, chunk_overlap_chars=50)
    chunks = chunk_markdown("guia.md", "# Inicio\nTexto útil\n\n## Paso\nAcción", config)
    assert chunks
    assert all(chunk.id.startswith("guia.md#") for chunk in chunks)
    assert chunk_markdown("guia.md", "# Inicio\nTexto útil\n\n## Paso\nAcción", config) == chunks


def test_repeated_heading_paths_have_unique_stable_ids() -> None:
    markdown = "## Paso\nPrimera acción.\n## Paso\nSegunda acción."
    chunks = chunk_markdown("guia.md", markdown, IndexConfig())
    assert len(chunks) == 2
    assert chunks[0].id != chunks[1].id
    assert chunk_markdown("guia.md", markdown, IndexConfig()) == chunks


def test_chunk_respects_effective_character_limit() -> None:
    config = IndexConfig(chunk_chars=10000, chunk_overlap_chars=100, max_tokens=10)
    chunks = chunk_markdown("guia.md", "x" * 1000, config)
    assert chunks
    assert all(len(chunk.text) <= 32 for chunk in chunks)


def test_document_containing_only_headings_produces_no_chunks() -> None:
    config = IndexConfig()
    assert chunk_markdown("only-headings.md", "# Intro\n## Instalacion\n### Uso", config) == []


def test_nested_headings_are_kept_as_context() -> None:
    chunks = chunk_markdown(
        "nested.md",
        "# Guia\n## Instalacion\n### Windows\nUsa el instalador local.",
        IndexConfig(),
    )
    assert len(chunks) == 1
    assert chunks[0].heading == "Guia > Instalacion > Windows"
    assert "Guia > Instalacion > Windows" in chunks[0].text
    assert "Usa el instalador local." in chunks[0].text


def test_empty_section_does_not_hide_following_content_section() -> None:
    chunks = chunk_markdown(
        "sections.md",
        "# Guia\n## Vacio\n## Configuracion\nDefine el puerto en 8000.",
        IndexConfig(),
    )
    assert len(chunks) == 1
    assert chunks[0].heading == "Guia > Configuracion"
    assert "Vacio" not in chunks[0].text
    assert "Define el puerto" in chunks[0].text


def test_short_informative_section_is_preserved() -> None:
    chunks = chunk_markdown(
        "short.md",
        "## Salud\nResponde HTTP 200.",
        IndexConfig(),
    )
    assert len(chunks) == 1
    assert chunks[0].text.endswith("Responde HTTP 200.")


def test_chunk_preserves_relative_path_and_heading_metadata() -> None:
    chunks = chunk_markdown(
        "docs/api.md",
        "# API\n## Salud\nComprueba el estado.",
        IndexConfig(),
    )
    assert len(chunks) == 1
    assert chunks[0].document_path == "docs/api.md"
    assert chunks[0].id.startswith("docs/api.md#")
    assert chunks[0].heading == "API > Salud"

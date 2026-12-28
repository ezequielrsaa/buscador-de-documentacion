from pathlib import Path

import pytest

from docsearch.evaluation.runner import load_queries
from docsearch.exceptions import DocSearchError


def test_duplicate_query_id(tmp_path: Path) -> None:
    path = tmp_path / "queries.jsonl"
    path.write_text(
        '{"id":"q","query":"uno","relevant_chunk_ids":["a"]}\n'
        '{"id":"q","query":"dos","relevant_chunk_ids":["a"]}\n',
        encoding="utf-8",
    )
    with pytest.raises(DocSearchError, match="Duplicate query"):
        load_queries(path, {"a"})


def test_unknown_chunk_reference(tmp_path: Path) -> None:
    path = tmp_path / "queries.jsonl"
    path.write_text(
        '{"id":"q","query":"uno","relevant_chunk_ids":["missing"]}\n',
        encoding="utf-8",
    )
    with pytest.raises(DocSearchError, match="Unknown relevant"):
        load_queries(path, {"a"})

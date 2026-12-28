import hashlib
import json
import platform
import sys
import time
from pathlib import Path
from typing import cast

from docsearch.evaluation.baseline import TfidfBaseline
from docsearch.evaluation.metrics import mean_reciprocal_rank_at_k, recall_at_k
from docsearch.exceptions import DocSearchError
from docsearch.schemas import SearchResult
from docsearch.services.search import SearchService


def load_queries(path: Path, known_chunk_ids: set[str]) -> list[dict[str, object]]:
    queries: list[dict[str, object]] = []
    seen_ids: set[str] = set()
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise DocSearchError(f"Invalid JSONL at line {line_number}: {exc}") from exc
            query_id = row.get("id")
            query = row.get("query")
            relevant = row.get("relevant_chunk_ids")
            if not isinstance(query_id, str) or not query_id:
                raise DocSearchError(f"Missing id at line {line_number}")
            if query_id in seen_ids:
                raise DocSearchError(f"Duplicate query id: {query_id}")
            seen_ids.add(query_id)
            if not isinstance(query, str) or not query.strip():
                raise DocSearchError(f"Empty query at line {line_number}")
            if not isinstance(relevant, list) or not relevant:
                raise DocSearchError(f"Missing relevant_chunk_ids at line {line_number}")
            if len(relevant) != len(set(relevant)):
                raise DocSearchError(f"Duplicate relevant chunk id at line {line_number}")
            unknown = set(relevant) - known_chunk_ids
            if unknown:
                raise DocSearchError(
                    f"Unknown relevant chunk ids at line {line_number}: {sorted(unknown)}"
                )
            queries.append({"id": query_id, "query": query, "relevant_chunk_ids": relevant})
    if not queries:
        raise DocSearchError("The evaluation file contains no queries")
    return queries


def run_evaluation(
    service: SearchService,
    queries_path: Path,
    top_k: int = 5,
) -> dict[str, object]:
    chunks = service.chunks
    chunk_ids = [chunk.id for chunk in chunks]
    queries = load_queries(queries_path, set(chunk_ids))
    baseline = TfidfBaseline(chunk_ids, [chunk.text for chunk in chunks])

    semantic_recalls: list[float] = []
    semantic_mrr: list[float] = []
    baseline_recalls: list[float] = []
    baseline_mrr: list[float] = []
    semantic_latencies: list[float] = []
    query_details: list[dict[str, object]] = []

    for row in queries:
        query_id = str(row["id"])
        query = str(row["query"])
        relevant_value = row["relevant_chunk_ids"]
        if not isinstance(relevant_value, list):
            raise DocSearchError("Invalid relevant_chunk_ids value")
        relevant = {str(chunk_id) for chunk_id in relevant_value}

        started = time.perf_counter()
        semantic_results: list[SearchResult] = service.search(query, top_k)
        semantic_latencies.append(time.perf_counter() - started)
        semantic_ids = [result.chunk_id for result in semantic_results]

        baseline_ids = baseline.search(query, top_k)
        semantic_rank_by_id = {
            chunk_id: rank for rank, chunk_id in enumerate(semantic_ids, start=1)
        }
        baseline_rank_by_id = {
            chunk_id: rank for rank, chunk_id in enumerate(baseline_ids, start=1)
        }
        semantic_recalls.append(recall_at_k(relevant, semantic_ids, top_k))
        semantic_mrr.append(mean_reciprocal_rank_at_k(relevant, semantic_ids, top_k))
        baseline_recalls.append(recall_at_k(relevant, baseline_ids, top_k))
        baseline_mrr.append(mean_reciprocal_rank_at_k(relevant, baseline_ids, top_k))
        query_details.append(
            {
                "id": query_id,
                "query": query,
                "relevant_chunk_ids": sorted(relevant),
                "semantic": {
                    "retrieved_chunk_ids": semantic_ids,
                    "relevant_ranks": {
                        chunk_id: semantic_rank_by_id.get(chunk_id) for chunk_id in sorted(relevant)
                    },
                    "first_relevant_rank": min(
                        (
                            semantic_rank_by_id[chunk_id]
                            for chunk_id in relevant
                            if chunk_id in semantic_rank_by_id
                        ),
                        default=None,
                    ),
                },
                "tfidf_baseline": {
                    "retrieved_chunk_ids": baseline_ids,
                    "relevant_ranks": {
                        chunk_id: baseline_rank_by_id.get(chunk_id) for chunk_id in sorted(relevant)
                    },
                    "first_relevant_rank": min(
                        (
                            baseline_rank_by_id[chunk_id]
                            for chunk_id in relevant
                            if chunk_id in baseline_rank_by_id
                        ),
                        default=None,
                    ),
                },
            }
        )

    average_semantic_latency = (
        sum(semantic_latencies) / len(semantic_latencies) if semantic_latencies else 0.0
    )
    corpus_digest = hashlib.sha256(
        "\n".join(f"{chunk.id}\0{chunk.text}" for chunk in chunks).encode("utf-8")
    ).hexdigest()
    return {
        "top_k": top_k,
        "query_count": len(queries),
        "corpus": {"chunk_count": len(chunks), "sha256": corpus_digest},
        "semantic": {
            "recall_at_k": sum(semantic_recalls) / len(semantic_recalls),
            "mrr_at_k": sum(semantic_mrr) / len(semantic_mrr),
            "mean_query_latency_seconds": average_semantic_latency,
        },
        "tfidf_baseline": {
            "recall_at_k": sum(baseline_recalls) / len(baseline_recalls),
            "mrr_at_k": sum(baseline_mrr) / len(baseline_mrr),
        },
        "per_query": query_details,
    }


def write_evaluation_outputs(
    result: dict[str, object],
    output_dir: Path,
    model_name: str,
    chunking: dict[str, object],
) -> tuple[Path, Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "results.json"
    markdown_path = output_dir / "summary.md"
    details_path = output_dir / "query_details.json"
    details = result["per_query"]
    if not isinstance(details, list):
        raise DocSearchError("Evaluation result is missing per-query details")
    report = {
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "model": model_name,
            "chunking": chunking,
        },
        "metrics": result,
        "limitations": [
            "El corpus y las etiquetas son demostrativos.",
            "No constituyen un benchmark general.",
            "La métrica mide el corpus proporcionado, no calidad universal.",
        ],
    }
    json_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    details_path.write_text(
        json.dumps(details, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    semantic = cast(dict[str, float], result["semantic"])
    baseline = cast(dict[str, float], result["tfidf_baseline"])
    corpus = cast(dict[str, object], result["corpus"])
    markdown_path.write_text(
        "# Resumen de evaluación\n\n"
        f"- Modelo: `{model_name}`\n"
        f"- Consultas: `{result['query_count']}`\n"
        f"- top-k: `{result['top_k']}`\n"
        f"- Python: `{sys.version.split()[0]}` (`{platform.platform()}`)\n"
        f"- Fragmentos: `{corpus['chunk_count']}`\n"
        f"- Huella del corpus: `{corpus['sha256']}`\n\n"
        "## Métricas\n\n"
        f"- Semántica Recall@k: `{semantic['recall_at_k']:.6f}`\n"
        f"- Semántica MRR@k: `{semantic['mrr_at_k']:.6f}`\n"
        f"- Latencia media: `{semantic['mean_query_latency_seconds']:.6f}` segundos\n"
        f"- TF-IDF Recall@k: `{baseline['recall_at_k']:.6f}`\n"
        f"- TF-IDF MRR@k: `{baseline['mrr_at_k']:.6f}`\n\n"
        "## Limitaciones\n\n"
        "El conjunto pequeño es demostrativo y no constituye un benchmark general. "
        "El conjunto de fragmentos cambió respecto de la evaluación inicial al quitar "
        "fragmentos compuestos solo por encabezados.\n\n"
        "Los rangos y resultados individuales están en `query_details.json`.\n",
        encoding="utf-8",
    )
    return json_path, markdown_path, details_path

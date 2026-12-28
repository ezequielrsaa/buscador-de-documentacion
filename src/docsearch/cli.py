import json
from pathlib import Path
from typing import Annotated

import typer

from docsearch.config import CHUNKING_VERSION, DEFAULT_MODEL_NAME, IndexConfig
from docsearch.embeddings.sentence_transformer import SentenceTransformerProvider
from docsearch.evaluation.runner import run_evaluation, write_evaluation_outputs
from docsearch.exceptions import DocSearchError
from docsearch.services.indexing import index_folder
from docsearch.services.search import SearchService
from docsearch.storage.local import LocalIndex

app = typer.Typer(add_completion=False, help="Busqueda semantica local para Markdown.")


@app.command("index")
def index_command(
    source_dir: Annotated[Path, typer.Argument(help="Carpeta con archivos .md")],
    index_dir: Annotated[
        Path,
        typer.Option("--index-dir", help="Directorio del indice"),
    ] = Path(".docsearch"),
    model: Annotated[str | None, typer.Option(help="Modelo Sentence Transformers")] = None,
    chunk_chars: Annotated[int, typer.Option(help="Longitud aproximada de cada fragmento")] = 1800,
    overlap: Annotated[int, typer.Option(help="Solapamiento entre fragmentos")] = 150,
    batch_size: Annotated[int, typer.Option(help="Tamaño de lote")] = 8,
) -> None:
    """Index Markdown documents."""
    try:
        config = IndexConfig(
            model_name=model or DEFAULT_MODEL_NAME,
            chunk_chars=chunk_chars,
            chunk_overlap_chars=overlap,
            batch_size=batch_size,
        )
        provider = SentenceTransformerProvider(config.model_name, device="cpu")
        summary = index_folder(source_dir, index_dir, provider, config)
        typer.echo("Indexación completada:")
        typer.echo(f"  Documentos leídos: {summary.documents_read}")
        typer.echo(f"  Fragmentos totales: {summary.total_chunks}")
        typer.echo(f"  Embeddings reutilizados: {summary.reused_embeddings}")
        typer.echo(f"  Embeddings calculados: {summary.computed_embeddings}")
        typer.echo(f"  Fragmentos retirados del índice: {summary.removed_chunks}")
    except (DocSearchError, ValueError, RuntimeError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc


@app.command("search")
def search_command(
    query: Annotated[str, typer.Argument(help="Consulta de busqueda")],
    index_dir: Annotated[Path, typer.Option("--index-dir")] = Path(".docsearch"),
    top_k: Annotated[int, typer.Option("--top-k", min=1, help="Cantidad de resultados")] = 5,
    model: Annotated[str | None, typer.Option(help="Modelo Sentence Transformers")] = None,
    json_output: Annotated[bool, typer.Option("--json", help="Emitir JSON")] = False,
) -> None:
    """Search an existing index."""
    try:
        config = IndexConfig(model_name=model or DEFAULT_MODEL_NAME)
        if not LocalIndex(index_dir).manifest_path.exists():
            from docsearch.exceptions import IndexNotFoundError

            raise IndexNotFoundError(f"Index does not exist: {LocalIndex(index_dir).manifest_path}")
        provider = SentenceTransformerProvider(config.model_name, device="cpu")
        service = SearchService.open(index_dir, provider, config)
        results = service.search(query, top_k)
        payload = [
            {
                "chunk_id": result.chunk_id,
                "document_path": result.document_path,
                "heading": result.heading,
                "text": result.text,
                "score": result.score,
            }
            for result in results
        ]
        if json_output:
            typer.echo(json.dumps(payload, ensure_ascii=False))
            return
        if not payload:
            typer.echo("No hay fragmentos en el indice.")
            return
        for position, result in enumerate(payload, start=1):
            typer.echo(
                f"{position}. {result['chunk_id']} | {result['document_path']} | "
                f"{result['heading'] or '-'} | score={result['score']:.6f}"
            )
            typer.echo(str(result["text"]))
    except (DocSearchError, ValueError, RuntimeError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc


@app.command("evaluate")
def evaluate_command(
    queries_path: Annotated[Path, typer.Argument(help="Archivo JSONL con consultas")],
    index_dir: Annotated[Path, typer.Option("--index-dir")] = Path(".docsearch"),
    top_k: Annotated[int, typer.Option("--top-k", min=1)] = 5,
    model: Annotated[str | None, typer.Option(help="Modelo Sentence Transformers")] = None,
) -> None:
    """Evaluate semantic search against TF-IDF."""
    try:
        config = IndexConfig(model_name=model or DEFAULT_MODEL_NAME)
        if not LocalIndex(index_dir).manifest_path.exists():
            from docsearch.exceptions import IndexNotFoundError

            raise IndexNotFoundError(f"Index does not exist: {LocalIndex(index_dir).manifest_path}")
        provider = SentenceTransformerProvider(config.model_name, device="cpu")
        service = SearchService.open(index_dir, provider, config)
        metrics = run_evaluation(service, queries_path, top_k)
        write_evaluation_outputs(
            metrics,
            Path("evaluation"),
            config.model_name,
            {
                "chunk_chars": config.chunk_chars,
                "chunk_overlap_chars": config.chunk_overlap_chars,
                "max_tokens": config.max_tokens,
                "chunking_version": CHUNKING_VERSION,
            },
        )
        typer.echo(json.dumps(metrics, ensure_ascii=False, indent=2))
    except (DocSearchError, ValueError, RuntimeError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc


@app.command("serve")
def serve_command(
    index_dir: Annotated[Path, typer.Option("--index-dir")] = Path(".docsearch"),
    host: Annotated[str, typer.Option(help="Interfaz de escucha")] = "127.0.0.1",
    port: Annotated[int, typer.Option(help="Puerto")] = 8000,
) -> None:
    """Serve the local FastAPI application."""
    from docsearch.api import run_server

    run_server(index_dir=index_dir, host=host, port=port)

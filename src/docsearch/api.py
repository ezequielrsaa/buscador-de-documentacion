import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from docsearch.config import DEFAULT_MODEL_NAME, IndexConfig
from docsearch.embeddings.base import EmbeddingProvider
from docsearch.embeddings.sentence_transformer import SentenceTransformerProvider
from docsearch.exceptions import DocSearchError, EmptyQueryError
from docsearch.services.search import SearchService


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=1000)
    top_k: int = Field(default=5, ge=1, le=100)


class SearchResponseItem(BaseModel):
    chunk_id: str
    document_path: str
    heading: str | None
    text: str
    score: float


def create_app(
    index_dir: Path = Path(".docsearch"),
    model_name: str = DEFAULT_MODEL_NAME,
    provider: EmbeddingProvider | None = None,
) -> FastAPI:
    config = IndexConfig(model_name=model_name)
    active_provider = provider

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        try:
            provider_to_use = active_provider
            if provider_to_use is None:
                provider_to_use = SentenceTransformerProvider(config.model_name, device="cpu")
            app.state.search_service = SearchService.open(index_dir, provider_to_use, config)
        except DocSearchError as exc:
            raise RuntimeError(f"Unable to load index: {exc}") from exc
        app.state.inference_semaphore = asyncio.Semaphore(1)
        yield

    app = FastAPI(
        title="semantic-doc-search",
        description="API local de demostracion para busqueda semantica de Markdown.",
        lifespan=lifespan,
    )

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/search", response_model=list[SearchResponseItem])
    async def search(request: SearchRequest) -> list[SearchResponseItem]:
        semaphore = app.state.inference_semaphore
        service = app.state.search_service
        try:
            async with semaphore:
                results = await asyncio.to_thread(
                    service.search,
                    request.query,
                    request.top_k,
                )
        except EmptyQueryError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except DocSearchError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

        return [
            SearchResponseItem(
                chunk_id=result.chunk_id,
                document_path=result.document_path,
                heading=result.heading,
                text=result.text,
                score=result.score,
            )
            for result in results
        ]

    return app


def run_server(
    index_dir: Path,
    host: str = "127.0.0.1",
    port: int = 8000,
) -> None:
    uvicorn.run(create_app(index_dir), host=host, port=port, workers=1)

from dataclasses import asdict, dataclass

DEFAULT_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
CHUNKING_VERSION = 2


@dataclass(frozen=True)
class IndexConfig:
    model_name: str = DEFAULT_MODEL_NAME
    chunk_chars: int = 1800
    chunk_overlap_chars: int = 150
    max_tokens: int = 510
    batch_size: int = 8

    def __post_init__(self) -> None:
        if not self.model_name.strip():
            raise ValueError("model_name cannot be empty")
        if self.chunk_chars <= 0:
            raise ValueError("chunk_chars must be greater than zero")
        if self.chunk_overlap_chars < 0:
            raise ValueError("chunk_overlap_chars cannot be negative")
        if self.chunk_overlap_chars >= self.chunk_chars:
            raise ValueError("chunk_overlap_chars must be smaller than chunk_chars")
        if self.max_tokens < 2:
            raise ValueError("max_tokens must be at least 2")
        if self.batch_size <= 0:
            raise ValueError("batch_size must be greater than zero")

    def as_dict(self) -> dict[str, object]:
        return {**asdict(self), "chunking_version": CHUNKING_VERSION}

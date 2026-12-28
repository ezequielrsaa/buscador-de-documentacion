from typing import Any, cast

import numpy as np
from sentence_transformers import SentenceTransformer


class SentenceTransformerProvider:
    def __init__(self, model_name: str, device: str = "cpu") -> None:
        self.model_name = model_name
        self._model = SentenceTransformer(model_name, device=device)
        dimension_getter = getattr(self._model, "get_embedding_dimension", None)
        if callable(dimension_getter):
            dimension = dimension_getter()
        else:
            dimension = self._model.get_sentence_embedding_dimension()
        if dimension is None:
            raise RuntimeError("The embedding model did not expose a dimension")
        self._dimension = int(dimension)

    @property
    def model_revision(self) -> str:
        return getattr(self._model, "revision", "unknown")

    @property
    def dimension(self) -> int:
        return self._dimension

    def encode(
        self,
        texts: list[str],
        batch_size: int = 8,
    ) -> np.ndarray[Any, Any]:
        embeddings = self._model.encode(
            texts,
            batch_size=batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return cast(np.ndarray[Any, Any], np.asarray(embeddings, dtype=np.float32))

from typing import Any, Protocol

import numpy as np


class EmbeddingProvider(Protocol):
    """Small interface shared by real and test embedding providers."""

    @property
    def model_name(self) -> str: ...

    @property
    def model_revision(self) -> str: ...

    @property
    def dimension(self) -> int: ...

    def encode(self, texts: list[str], batch_size: int = 8) -> np.ndarray[Any, Any]: ...

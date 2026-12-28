import numpy as np
import pytest


class FakeEmbeddingProvider:
    model_name = "fake-model"
    model_revision = "fake-v1"
    dimension = 4

    def encode(self, texts: list[str], batch_size: int = 8) -> np.ndarray:
        vectors = []
        for text in texts:
            text = text.lower()
            vectors.append(
                [
                    float(text.count("python")),
                    float(text.count("markdown")),
                    float(text.count("entorno")),
                    float(len(text) % 17),
                ]
            )
        matrix = np.asarray(vectors, dtype=np.float32)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1
        return matrix / norms


@pytest.fixture
def fake_provider() -> FakeEmbeddingProvider:
    return FakeEmbeddingProvider()

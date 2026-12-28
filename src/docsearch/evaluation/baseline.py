import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


class TfidfBaseline:
    def __init__(self, chunk_ids: list[str], texts: list[str]) -> None:
        self.chunk_ids = chunk_ids
        self.vectorizer = TfidfVectorizer()
        self.matrix = self.vectorizer.fit_transform(texts)

    def search(self, query: str, top_k: int) -> list[str]:
        vector = self.vectorizer.transform([query])
        scores = np.asarray((self.matrix @ vector.T).toarray()).ravel()
        count = min(top_k, len(self.chunk_ids))
        indices = np.argsort(-scores, kind="stable")[:count]
        return [self.chunk_ids[int(index)] for index in indices]

def recall_at_k(relevant: set[str], retrieved: list[str], k: int) -> float:
    if not relevant:
        return 0.0
    retrieved_set = set(retrieved[:k])
    return len(relevant & retrieved_set) / len(relevant)


def mean_reciprocal_rank_at_k(relevant: set[str], retrieved: list[str], k: int) -> float:
    for position, chunk_id in enumerate(retrieved[:k], start=1):
        if chunk_id in relevant:
            return 1.0 / position
    return 0.0

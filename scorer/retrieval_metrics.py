"""
Retrieval metrics computed from a `relevance` array, aligned in rank order with
whatever was retrieved — NOT from chunk IDs. The array comes from
passage_matching.match_retrieved_to_golden(), which decides relevance by text
overlap with hand-picked golden passages, so these metrics stay valid across
any future re-chunking or re-embedding.
"""
import math


def precision_at_k(relevance: list, k=None) -> float:
    """Of the retrieved chunks, what fraction are actually relevant?"""
    if k is not None:
        relevance = relevance[:k]
    if not relevance:
        return 0.0
    return sum(relevance) / len(relevance)


def recall_at_k(relevance: list, total_golden_passages: int, k=None):
    """Of all the golden passages that exist for this question, how many were actually found?
    Note: this counts passages FOUND (by any chunk, anywhere in the ranked list down to k),
    not chunks matched — one golden passage found by two chunks still only counts once."""
    if total_golden_passages == 0:
        return None  # undefined — no ground truth for this question (broad/unanswerable)
    if k is not None:
        relevance = relevance[:k]
    found = sum(1 for r in relevance if r)
    return min(found, total_golden_passages) / total_golden_passages


def reciprocal_rank(relevance: list) -> float:
    """1 / (rank of the first relevant chunk). 0 if nothing retrieved was relevant."""
    for rank, is_relevant in enumerate(relevance, start=1):
        if is_relevant:
            return 1.0 / rank
    return 0.0


def dcg_at_k(relevance_scores: list, k=None) -> float:
    if k is not None:
        relevance_scores = relevance_scores[:k]
    return sum(score / math.log2(i + 1) for i, score in enumerate(relevance_scores, start=1) if score > 0)


def ndcg_at_k(relevance_scores: list, k=None):
    """Ranking quality using the graded overlap scores (0.0-1.0) from passage_matching."""
    if not relevance_scores or all(s == 0 for s in relevance_scores):
        return None
    actual = dcg_at_k(relevance_scores, k)
    ideal = dcg_at_k(sorted(relevance_scores, reverse=True), k)
    if ideal == 0:
        return 0.0
    return actual / ideal
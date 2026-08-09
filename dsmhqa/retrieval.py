import numpy as np
from rank_bm25 import BM25Okapi


class BM25:
    def __init__(self, corpus_tokens):
        self.model = BM25Okapi(corpus_tokens)

    def rank(self, query_tokens, k):
        scores = self.model.get_scores(query_tokens)
        return list(np.argsort(scores)[::-1][:k])


class Dense:
    def __init__(self, corpus_emb):
        E = np.asarray(corpus_emb, dtype=float)
        self.E = E / np.clip(np.linalg.norm(E, axis=1, keepdims=True), 1e-12, None)

    def rank(self, query_emb, k):
        q = np.asarray(query_emb, dtype=float)
        q = q / (np.linalg.norm(q) or 1.0)
        return list(np.argsort(self.E @ q)[::-1][:k])


def rrf(rankings, k=60):
    fused = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking):
            fused[idx] = fused.get(idx, 0.0) + 1.0 / (k + rank)
    return sorted(fused, key=fused.get, reverse=True)

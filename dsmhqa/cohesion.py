import itertools

import numpy as np


def _unit(emb):
    E = np.asarray(emb, dtype=float)
    return E / np.clip(np.linalg.norm(E, axis=1, keepdims=True), 1e-12, None)


def cohesion(emb):
    E = _unit(emb)
    n = E.shape[0]
    if n < 2:
        return 0.0
    S = E @ E.T
    return float((S.sum() - np.trace(S)) / (n * (n - 1)))


def pairwise(emb):
    E = _unit(emb)
    return [float(E[a] @ E[b]) for a, b in itertools.combinations(range(E.shape[0]), 2)]

import itertools

import numpy as np

from dsmhqa.construction import _cliques


def brute(idx, n, edge):
    return [c for c in itertools.combinations(sorted(idx), n)
            if all(edge(a, b) for a, b in itertools.combinations(c, 2))]


def make_edge(seed, m, p):
    rng = np.random.default_rng(seed)
    A = rng.random((m, m)) < p
    A = np.triu(A, 1)
    A = A + A.T
    return lambda a, b: bool(A[a, b])


def test_cliques_match_brute_force():
    for seed in range(20):
        for m, p in [(10, 0.5), (14, 0.3), (14, 0.7)]:
            edge = make_edge(seed, m, p)
            idx = list(range(m))
            assert _cliques(idx, 3, edge) == brute(idx, 3, edge)


def test_cliques_respect_cap_and_key():
    m = 16
    edge = make_edge(1, m, 0.6)
    idx = list(range(m))
    rng = np.random.default_rng(0)
    w = rng.random(m)
    key = lambda c: float(sum(w[list(c)]))
    full = _cliques(idx, 3, edge)
    capped = _cliques(idx, 3, edge, cap=5, key=key)
    assert len(capped) == min(5, len(full))
    assert capped == sorted(full, key=key)[:5]
    assert set(capped) <= set(full)


def test_cliques_empty_when_no_edges():
    assert _cliques(list(range(8)), 3, lambda a, b: False) == []

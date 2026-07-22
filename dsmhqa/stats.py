import numpy as np
from scipy import stats


def mcnemar(a, b, exact=True):
    a = list(a)
    b = list(b)
    n = len(a)
    both = sum(1 for x, y in zip(a, b) if x and y)
    a_only = sum(1 for x, y in zip(a, b) if x and not y)
    b_only = sum(1 for x, y in zip(a, b) if not x and y)
    m = a_only + b_only
    if exact:
        p = min(1.0, 2 * stats.binom.cdf(min(a_only, b_only), m, 0.5)) if m else 1.0
    else:
        chi = (abs(a_only - b_only) - 1) ** 2 / m if m else 0.0
        p = float(stats.chi2.sf(chi, 1)) if m else 1.0
    acc_a = (both + a_only) / n
    acc_b = (both + b_only) / n
    diff = acc_a - acc_b
    var = (a_only + b_only - (a_only - b_only) ** 2 / n) / n ** 2 if n else 0.0
    half = 1.96 * var ** 0.5
    return {
        "n": n, "acc_a": acc_a, "acc_b": acc_b, "diff": diff,
        "ci": (diff - half, diff + half), "a_only": a_only, "b_only": b_only,
        "p_value": p,
    }


def _midrank(x):
    order = np.argsort(x)
    z = x[order]
    n = len(x)
    t = np.zeros(n)
    i = 0
    while i < n:
        j = i
        while j < n and z[j] == z[i]:
            j += 1
        t[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    out = np.empty(n)
    out[order] = t
    return out


def _fast_delong(preds, m):
    n = preds.shape[1] - m
    k = preds.shape[0]
    pos, neg = preds[:, :m], preds[:, m:]
    tx = np.array([_midrank(pos[r]) for r in range(k)])
    ty = np.array([_midrank(neg[r]) for r in range(k)])
    tz = np.array([_midrank(preds[r]) for r in range(k)])
    auc = tz[:, :m].sum(axis=1) / m / n - (m + 1) / 2 / n
    v01 = (tz[:, :m] - tx) / n
    v10 = 1 - (tz[:, m:] - ty) / m
    cov = np.cov(v01) / m + np.cov(v10) / n
    return auc, np.atleast_2d(cov)


def auc_variance(y, score):
    y = np.asarray(y)
    order = (-y).argsort(kind="mergesort")
    auc, cov = _fast_delong(np.asarray(score)[order][None, :], int(y.sum()))
    return float(auc[0]), float(cov[0, 0])


def delong(y, score_a, score_b):
    y = np.asarray(y)
    order = (-y).argsort(kind="mergesort")
    preds = np.vstack((np.asarray(score_a)[order], np.asarray(score_b)[order]))
    auc, cov = _fast_delong(preds, int(y.sum()))
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    delta = auc[1] - auc[0]
    se = float(np.sqrt(var)) if var > 0 else 0.0
    if se == 0:
        z, p = 0.0, 1.0
    else:
        z = delta / se
        p = 2 * stats.norm.sf(abs(z))
    return {"auc_a": float(auc[0]), "auc_b": float(auc[1]), "delta": float(delta),
            "z": float(z), "p_value": float(p)}

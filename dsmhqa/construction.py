import itertools

import numpy as np

from dsmhqa.cohesion import cohesion


def build_pair(qid, dist_emb, q_emb, n=3, clustered_min=0.55, diffuse_max=0.35,
               gap_min=0.20, floor=0.32, mode="per_rank", tol=0.06):
    D = np.asarray(dist_emb, dtype=float)
    q = np.asarray(q_emb, dtype=float)
    if D.shape[0] < 2 * n:
        return None
    qsim = D @ q
    info = {}
    for s in itertools.combinations(range(D.shape[0]), n):
        if min(qsim[i] for i in s) < floor:
            continue
        info[s] = (cohesion(D[list(s)]), sorted(float(qsim[i]) for i in s))
    hi = [(s, c, r) for s, (c, r) in info.items() if c >= clustered_min]
    lo = [(s, c, r) for s, (c, r) in info.items() if c <= diffuse_max]
    best = None
    for sh, ch, rh in hi:
        for sl, cl, rl in lo:
            if set(sh) & set(sl) or ch - cl < gap_min:
                continue
            if mode == "per_rank":
                rank_gap = max(abs(a - b) for a, b in zip(rh, rl))
            else:
                rank_gap = abs(np.mean(rh) - np.mean(rl))
            if rank_gap > tol:
                continue
            score = (ch - cl) - 2 * rank_gap
            if best is None or score > best["score"]:
                best = {
                    "qid": qid,
                    "clustered": list(sh), "diffuse": list(sl),
                    "coh_clustered": ch, "coh_diffuse": cl,
                    "rel_clustered": rh, "rel_diffuse": rl,
                    "rank_gap": float(rank_gap), "score": float(score),
                }
    return best

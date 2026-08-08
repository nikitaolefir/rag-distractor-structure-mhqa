import itertools
from collections import Counter

import numpy as np

from dsmhqa.cohesion import cohesion
from dsmhqa.entities import entities


def build_pair_naive(qid, dist_emb, q_emb, gold_emb, n=3, clustered_min=0.55,
                     diffuse_max=0.35, gap_min=0.20, floor=0.32, mode="per_rank",
                     tol=0.06):
    D = np.asarray(dist_emb, dtype=float)
    q = np.asarray(q_emb, dtype=float)
    G = np.asarray(gold_emb, dtype=float)
    if D.shape[0] < 2 * n:
        return None
    qsim = D @ q
    gsim = (D @ G.T).max(axis=1)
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
                gh = float(np.mean([gsim[i] for i in sh]))
                gl = float(np.mean([gsim[i] for i in sl]))
                best = {
                    "qid": qid,
                    "clustered": list(sh), "diffuse": list(sl),
                    "coh_clustered": ch, "coh_diffuse": cl,
                    "gold_clustered": gh, "gold_diffuse": gl,
                    "shared": [],
                    "rank_gap": float(rank_gap), "gold_gap": abs(gh - gl),
                    "score": float(score),
                }
    return best


def _cliques(idx, n, edge, cap=None, key=None):
    adj = {i: {j for j in idx if j != i and edge(min(i, j), max(i, j))} for i in idx}
    out = []
    for c in itertools.combinations(sorted(idx), n):
        if all(b in adj[a] for a, b in itertools.combinations(c, 2)):
            out.append(c)
            if cap and key is None and len(out) >= cap:
                break
    if cap and key is not None and len(out) > cap:
        out = sorted(out, key=key)[:cap]
    return out


def build_pair(qid, dist_emb, dist_texts, dist_titles, q_emb, gold_emb, n=3,
               dup_cap=0.88, sim_lo=0.35, diffuse_max=0.40, floor=0.32,
               tol=0.08, gtol=0.08, broad_frac=0.5, gap_min=0.20,
               q_ent=None, gold_ent=None, etol=0.34, cap=None, dist_ent=None, drop_ent=None, min_shared=1):
    D = np.asarray(dist_emb, dtype=float)
    q = np.asarray(q_emb, dtype=float)
    G = np.asarray(gold_emb, dtype=float)
    m = D.shape[0]
    if m < 2 * n:
        return None
    ent = dist_ent if dist_ent is not None else entities(dist_texts, dist_titles)
    cnt = Counter(e for s in ent for e in s)
    broad = {e for e, k in cnt.items() if k > broad_frac * m}
    if drop_ent:
        broad = broad | drop_ent
    ent = [{e for e in s if e not in broad} for s in ent]
    q_ent = q_ent or set()
    gold_ent = gold_ent or set()
    qov = [len(s & q_ent) for s in ent]
    gov = [len(s & gold_ent) for s in ent]
    S = D @ D.T
    qsim = D @ q
    gsim = (D @ G.T).max(axis=1)
    idx = [i for i in range(m) if qsim[i] >= floor]

    def clus_edge(a, b):
        return len(ent[a] & ent[b]) >= min_shared and sim_lo <= S[a, b] <= dup_cap

    def diff_edge(a, b):
        return len(ent[a] & ent[b]) == 0 and S[a, b] <= diffuse_max

    def coh(c):
        return float(np.mean([S[a, b] for a, b in itertools.combinations(c, 2)]))

    clustered = _cliques(idx, n, clus_edge)
    diffuse = _cliques(idx, n, diff_edge, cap=cap, key=coh)
    if cap and len(clustered) > cap:
        clustered = sorted(clustered, key=coh, reverse=True)[:cap]
    best = None
    for ch in clustered:
        rh = sorted(float(qsim[i]) for i in ch)
        gh = float(np.mean([gsim[i] for i in ch]))
        ch_coh = coh(ch)
        ch_titles = {dist_titles[i] for i in ch}
        ch_texts = {dist_texts[i] for i in ch}
        qh = float(np.mean([qov[i] for i in ch]))
        eh = float(np.mean([gov[i] for i in ch]))
        shared = sorted({e for a, b in itertools.combinations(ch, 2) for e in ent[a] & ent[b]})
        min_link = min(len(ent[a] & ent[b]) for a, b in itertools.combinations(ch, 2))
        for cl in diffuse:
            if set(ch) & set(cl) or ch_titles & {dist_titles[i] for i in cl}:
                continue
            if ch_texts & {dist_texts[i] for i in cl}:
                continue
            cl_coh = coh(cl)
            if ch_coh - cl_coh < gap_min:
                continue
            rl = sorted(float(qsim[i]) for i in cl)
            gl = float(np.mean([gsim[i] for i in cl]))
            rank_gap = max(abs(a - b) for a, b in zip(rh, rl))
            gold_gap = abs(gh - gl)
            if rank_gap > tol or gold_gap > gtol:
                continue
            qgap = abs(qh - float(np.mean([qov[i] for i in cl])))
            egap = abs(eh - float(np.mean([gov[i] for i in cl])))
            if qgap > etol or egap > etol:
                continue
            score = -(rank_gap + gold_gap + 0.1 * (qgap + egap))
            if best is None or score > best["score"]:
                best = {
                    "qid": qid,
                    "clustered": list(ch), "diffuse": list(cl),
                    "coh_clustered": ch_coh, "coh_diffuse": cl_coh,
                    "gold_clustered": gh, "gold_diffuse": gl,
                    "shared": shared, "min_link": int(min_link),
                    "rank_gap": float(rank_gap), "gold_gap": float(gold_gap),
                    "qent_gap": float(qgap), "gent_gap": float(egap),
                    "score": float(score),
                }
    return best

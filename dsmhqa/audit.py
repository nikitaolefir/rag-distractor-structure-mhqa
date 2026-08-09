import json
import os
import re

import numpy as np

from dsmhqa.data import load_questions
from dsmhqa.entities import entities

CACHE = "results/.qid_cache"


def _norm(s):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", str(s).lower())).strip()


def split_qids(dataset, split):
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, f"{dataset}_{split}.json")
    if os.path.exists(path):
        with open(path) as fh:
            return set(json.load(fh))
    ids = [q["qid"] for q in load_questions(dataset, split=split)]
    with open(path, "w") as fh:
        json.dump(ids, fh)
    return set(ids)


def check_provenance(conditions, expected_split):
    out = []
    by = {}
    for it in conditions:
        by.setdefault(it["dataset"], []).append(it)
    for ds, items in sorted(by.items()):
        declared = {it.get("split") for it in items}
        if declared != {expected_split}:
            out.append(("FAIL", f"{ds}: split field is {declared}, expected {{{expected_split}}}"))
            continue
        ids = split_qids(ds, expected_split)
        stray = [it["qid"] for it in items if it["qid"] not in ids]
        if stray:
            out.append(("FAIL", f"{ds}: {len(stray)}/{len(items)} qids are NOT in the {expected_split} split"))
        else:
            out.append(("ok", f"{ds}: all {len(items)} qids verified present in {expected_split}"))
    return out


def check_structure(conditions, n_distractors):
    bad_n = bad_gold = tex = tit = goldcol = dupdist = 0
    for it in conditions:
        cl, df, g = it["clustered"], it["diffuse"], it["gold"]
        if len(cl) != n_distractors or len(df) != n_distractors:
            bad_n += 1
        if not g:
            bad_gold += 1
        ct, dt = {t for t, _ in cl}, {t for t, _ in df}
        cx, dx = {x for _, x in cl}, {x for _, x in df}
        gt, gx = {t for t, _ in g}, {x for _, x in g}
        if cx & dx:
            tex += 1
        if ct & dt:
            tit += 1
        if (ct | dt) & gt or (cx | dx) & gx:
            goldcol += 1
        if len(cx) < len(cl) or len(dx) < len(df):
            dupdist += 1
    n = len(conditions)
    out = [("FAIL" if bad_n else "ok", f"distractor count == {n_distractors} in both conditions: {n - bad_n}/{n}"),
           ("FAIL" if bad_gold else "ok", f"gold passages present: {n - bad_gold}/{n}"),
           ("FAIL" if tex else "ok", f"identical passage text in both conditions: {tex}"),
           ("WARN" if tit else "ok", f"same title in both conditions: {tit}"),
           ("FAIL" if goldcol else "ok", f"distractor colliding with a gold passage: {goldcol}"),
           ("FAIL" if dupdist else "ok", f"duplicate passage inside one condition: {dupdist}")]
    return out


def answer_leak(conditions):
    rows = []
    for it in conditions:
        a = _norm(it["answer"])
        if len(a) < 3:
            rows.append((False, False))
            continue
        rows.append((any(a in _norm(x) for _, x in it["clustered"]),
                     any(a in _norm(x) for _, x in it["diffuse"])))
    c = sum(r[0] for r in rows)
    d = sum(r[1] for r in rows)
    asym = sum(1 for r in rows if r[0] != r[1])
    return rows, [("WARN" if asym else "ok",
                   f"answer string inside a distractor: clustered {c}, diffuse {d}; "
                   f"asymmetric on {asym}/{len(rows)} items ({asym / max(len(rows), 1):.1%})")]


def entity_balance(conditions, sample=None):
    items = conditions if sample is None else conditions[:sample]
    qc, qd, gc, gd = [], [], [], []
    for it in items:
        qe = entities([it["question"]], [""])[0]
        ge = entities([x for _, x in it["gold"]], [t for t, _ in it["gold"]])
        gu = set().union(*ge) if ge else set()
        ec = entities([x for _, x in it["clustered"]], [t for t, _ in it["clustered"]])
        ed = entities([x for _, x in it["diffuse"]], [t for t, _ in it["diffuse"]])
        qc.append(np.mean([len(e & qe) for e in ec]))
        qd.append(np.mean([len(e & qe) for e in ed]))
        gc.append(np.mean([len(e & gu) for e in ec]))
        gd.append(np.mean([len(e & gu) for e in ed]))
    from scipy.stats import wilcoxon
    pq = wilcoxon(qc, qd).pvalue if np.ptp(np.array(qc) - np.array(qd)) else 1.0
    pg = wilcoxon(gc, gd).pvalue if np.ptp(np.array(gc) - np.array(gd)) else 1.0
    stats = {"q_clustered": float(np.mean(qc)), "q_diffuse": float(np.mean(qd)), "q_p": float(pq),
             "gold_clustered": float(np.mean(gc)), "gold_diffuse": float(np.mean(gd)), "gold_p": float(pg)}
    out = [("WARN" if pq < 0.05 else "ok",
            f"entity overlap with question: clustered {stats['q_clustered']:.3f} vs diffuse "
            f"{stats['q_diffuse']:.3f} (Wilcoxon p={pq:.2g})"),
           ("WARN" if pg < 0.05 else "ok",
            f"entity overlap with gold: clustered {stats['gold_clustered']:.3f} vs diffuse "
            f"{stats['gold_diffuse']:.3f} (Wilcoxon p={pg:.2g})")]
    return stats, out


def check_balance(balance, tol, gtol, gap_min=0.20):
    rg = balance.rank_gap.max()
    gg = balance.gold_gap.max()
    gap = balance.coh_clustered - balance.coh_diffuse
    strong = (gap >= gap_min).mean()
    return [("FAIL" if rg > tol + 1e-9 else "ok", f"max question-relevance gap {rg:.3f} (tol {tol})"),
            ("FAIL" if gg > gtol + 1e-9 else "ok", f"max similarity-to-gold gap {gg:.3f} (tol {gtol})"),
            ("WARN" if strong < 0.95 else "ok",
             f"cohesion gap >= {gap_min}: {strong:.1%} of pairs (mean gap {gap.mean():.3f})")]


def composition(conditions):
    out = []
    for key in ["dataset", "split", "hops", "type"]:
        c = {}
        for it in conditions:
            c[it.get(key)] = c.get(it.get(key), 0) + 1
        out.append(f"  {key}: " + ", ".join(f"{k}={v}" for k, v in sorted(c.items(), key=lambda x: str(x[0]))))
    return out

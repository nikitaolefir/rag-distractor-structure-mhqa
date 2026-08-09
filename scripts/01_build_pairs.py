import argparse
import json
import os
from collections import Counter

import pandas as pd

from dsmhqa.config import load_config
from dsmhqa.construction import build_pair, build_pair_naive
from dsmhqa.data import distractors, gold, load_questions
from dsmhqa.entities import entities
from dsmhqa.embed import embed
from dsmhqa.pool import RetrievedPool


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--construction", choices=["clique", "naive"], default="clique")
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--restrict-qids", default=None)
    ap.add_argument("--prefix", default="")
    ap.add_argument("--split", default=None)
    ap.add_argument("--pool", choices=["dataset", "retrieved"], default="dataset")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    c = cfg.get("construction")
    nv = cfg.get("naive")
    model_name = cfg.get("embedding.model")
    dataset = args.dataset or cfg.get("data.dataset")
    split = args.split or cfg.get("data.split")
    n = c["n_distractors"]

    keep = None
    if args.restrict_qids:
        with open(args.restrict_qids) as fh:
            keep = set(json.load(fh))

    questions = load_questions(dataset, split=split, limit=args.limit or cfg.get("data.limit"))
    if keep is not None:
        questions = [q for q in questions if q["qid"] in keep]
    pool = None
    if args.pool == "retrieved":
        pool = RetrievedPool(questions, model_name, df_frac=cfg.get("retrieval.df_frac", 0.02))
    pool_size = cfg.get("retrieval.pool_size", 50)

    conditions, balance = [], []
    dropped_total = Counter()
    for q in questions:
        g = gold(q)
        if len(g) < 1:
            continue
        dent = None
        if pool is not None:
            idx, dropped, qe, ge, _ = pool.candidates(q, g, pool_size,
                                                      gold_dup=cfg.get("retrieval.gold_dup", 0.88))
            dropped_total.update(dropped)
            d = [{"title": pool.titles[i], "text": pool.texts[i]} for i in idx]
            de = pool.emb[idx]
            dent = [pool.ent[i] for i in idx]
        else:
            gt = {p["title"] for p in g}
            gx = {p["text"] for p in g}
            d = [p for p in distractors(q) if p["title"] not in gt and p["text"] not in gx]
            de = embed([p["text"] for p in d], model_name) if len(d) >= 2 * n else None
            qe = embed([q["question"]], model_name)[0]
            ge = embed([p["text"] for p in g], model_name)
        if len(d) < 2 * n:
            continue
        if args.construction == "naive":
            pair = build_pair_naive(q["qid"], de, qe, ge, n=n, clustered_min=nv["clustered_min"],
                                    diffuse_max=nv["diffuse_max"], gap_min=nv["gap_min"],
                                    floor=nv["floor"], mode=nv["mode"], tol=nv["tol"])
        else:
            qent = entities([q["question"]], [""])[0]
            gent = set().union(*entities([p["text"] for p in g], [p["title"] for p in g]))
            pair = build_pair(q["qid"], de, [p["text"] for p in d], [p["title"] for p in d], qe, ge,
                              n=n, dup_cap=c["dup_cap"], sim_lo=c["sim_lo"],
                              diffuse_max=c["diffuse_max"], floor=c["floor"], tol=c["tol"],
                              gtol=c["gtol"], gap_min=c["gap_min"], q_ent=qent, gold_ent=gent,
                              etol=c["etol"], cap=c.get("cap"), dist_ent=dent, min_shared=c.get("min_shared", 1),
                              drop_ent=pool.drop_ent if pool else None)
        if not pair:
            continue
        used = set(pair["clustered"]) | set(pair["diffuse"])
        filler = [i for i in range(len(d)) if i not in used][:cfg.get("retrieval.filler", 5)]
        conditions.append({
            "qid": q["qid"], "question": q["question"], "answer": q["answer"],
            "type": q["type"], "hops": q["hops"], "dataset": dataset, "split": split,
            "pool": args.pool,
            "gold": [(p["title"], p["text"]) for p in g],
            "clustered": [(d[i]["title"], d[i]["text"]) for i in pair["clustered"]],
            "diffuse": [(d[i]["title"], d[i]["text"]) for i in pair["diffuse"]],
            "filler": [(d[i]["title"], d[i]["text"]) for i in filler],
        })
        balance.append({
            "qid": q["qid"], "dataset": dataset, "split": split,
            "coh_clustered": round(pair["coh_clustered"], 3), "coh_diffuse": round(pair["coh_diffuse"], 3),
            "gold_clustered": round(pair["gold_clustered"], 3), "gold_diffuse": round(pair["gold_diffuse"], 3),
            "gold_gap": round(pair["gold_gap"], 3), "rank_gap": round(pair["rank_gap"], 3),
            "qent_gap": round(pair.get("qent_gap", 0.0), 3), "gent_gap": round(pair.get("gent_gap", 0.0), 3),
            "min_link": pair.get("min_link", 0), "shared": "|".join(pair["shared"]),
        })

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, f"{args.prefix}conditions.json"), "w") as fh:
        json.dump(conditions, fh)
    pd.DataFrame(balance).to_csv(os.path.join(args.out, f"{args.prefix}balance_table.csv"), index=False)
    print(f"{dataset}/{args.construction}/{args.pool}: considered {len(questions)} -> built {len(conditions)} pairs")
    if dropped_total:
        print(f"  pool filters dropped: {dict(dropped_total)}")


if __name__ == "__main__":
    main()

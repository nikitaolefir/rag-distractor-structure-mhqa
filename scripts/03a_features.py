import argparse
import os
import re

import numpy as np
import pandas as pd

from dsmhqa.config import load_config
from dsmhqa.data import gold, load_questions
from dsmhqa.entities import entities
from dsmhqa.graph import build_graph, features
from dsmhqa.embed import embed
from dsmhqa.pool import RetrievedPool
from dsmhqa.readers import LocalReader
from dsmhqa.scoring import exact_match, normalize, token_f1

STRUCT = ["density", "n_communities", "modularity", "largest_cc_frac",
          "q_mean_dist", "q_bridge", "q_connected", "n_q_nodes"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--split", default="validation")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    model_name = cfg.get("embedding.model")
    k = cfg.get("retrieval.top_k")
    sim_thr = cfg.get("graph.sim_threshold")
    res = cfg.get("graph.resolution")
    dataset = args.dataset or cfg.get("data.dataset")
    out = args.out or f"results/study2_features_{dataset}.csv"

    corpus_questions = load_questions(dataset, split=args.split)
    pool = RetrievedPool(corpus_questions, model_name, df_frac=cfg.get("retrieval.df_frac", 0.002))
    questions = corpus_questions[:args.n]
    idf = pool.bm.model.idf
    print(f"{dataset}: corpus from {len(corpus_questions)} questions, features on {len(questions)}", flush=True)

    spec = cfg.get("readers")[0]
    reader = LocalReader(spec["name"], spec["model_id"])

    os.makedirs(os.path.dirname(out), exist_ok=True)
    rows, done = [], set()
    if os.path.exists(out):
        prev = pd.read_csv(out)
        rows = prev.to_dict("records")
        done = set(prev["qid"])
        print(f"resuming: {len(done)} rows already done", flush=True)

    added = 0
    for q in questions:
        if q["qid"] in done:
            continue
        if args.batch and added >= args.batch:
            break
        added += 1
        g = gold(q)
        fused, _ = pool.retrieve(q["question"], k)
        topk = fused[:k]
        gidx = [pool.index[p["title"]] for p in g if p["title"] in pool.index]
        ranks = [fused.index(i) + 1 if i in fused else len(fused) + 1 for i in gidx]
        recall = float(np.mean([1.0 if i in topk else 0.0 for i in gidx])) if gidx else 0.0

        ptitles = [pool.titles[i] for i in topk]
        ptexts = [pool.texts[i] for i in topk]
        ent = [pool.ent[i] for i in topk]
        qent = entities([q["question"]], [""])[0]
        q_nodes = [j for j, e in enumerate(ent) if e & qent]
        gr = build_graph(pool.emb[topk], sim_threshold=sim_thr, entities=ent, titles=ptitles)
        f = features(gr, q_nodes=q_nodes, resolution=res)

        pred, ppl = reader.answer_ppl(q["question"], list(zip(ptitles, ptexts)))
        pemb = pool.emb[topk]
        aemb = np.asarray(embed([pred if pred.strip() else " "], model_name)[0])
        qemb2 = np.asarray(embed([q["question"]], model_name)[0])
        a_ctx = pemb @ aemb
        npred = normalize(pred)
        qtok = re.findall(r"[a-z0-9]+", q["question"].lower())
        ga = normalize(q["answer"])
        row = {"qid": q["qid"], "dataset": dataset, "split": args.split, "type": q["type"],
               "hops": q["hops"],
               "correct": exact_match(pred, q["answer"]),
               "f1": round(token_f1(pred, q["answer"]), 4),
               "contains": int(bool(ga) and ga in normalize(pred)),
               "recall_at_k": recall,
               "gold_min_rank": float(min(ranks)) if ranks else float(len(fused) + 1),
               "gold_mean_rank": float(np.mean(ranks)) if ranks else float(len(fused) + 1),
               "avg_idf": float(np.mean([idf.get(t, 0.0) for t in qtok])) if qtok else 0.0,
               "q_len": float(len(qtok)),
               "answer_perplexity": float(ppl),
               "pred": pred,
               "ans_q_sim": float(aemb @ qemb2),
               "ans_ctx_max": float(a_ctx.max()),
               "ans_ctx_mean": float(a_ctx.mean()),
               "ans_ctx_top_rank": float(int(np.argmax(a_ctx)) + 1),
               "ans_grounded": int(bool(npred) and any(npred in normalize(t) for t in ptexts)),
               "ans_len": float(len(pred.split()))}
        for s in STRUCT:
            row[s] = float(f[s])
        rows.append(row)
        if added % 50 == 0:
            pd.DataFrame(rows).to_csv(out, index=False)
            print(f"  {len(rows)}/{len(questions)} recall={np.mean([r['recall_at_k'] for r in rows]):.2f} "
                  f"acc={np.mean([r['correct'] for r in rows]):.2f}", flush=True)

    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"wrote {len(rows)} rows -> {out}")


if __name__ == "__main__":
    main()

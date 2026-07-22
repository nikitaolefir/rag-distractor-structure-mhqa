import argparse
import json
import os

import pandas as pd

from dsmhqa.config import load_config
from dsmhqa.construction import build_pair
from dsmhqa.data import distractors, gold, load_questions
from dsmhqa.embed import embed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    c = cfg.get("construction")
    model_name = cfg.get("embedding.model")

    questions = load_questions(cfg.get("data.dataset"), limit=cfg.get("data.limit"))
    conditions, balance = [], []
    for q in questions:
        d = distractors(q)
        if len(d) < 2 * c["n_distractors"]:
            continue
        de = embed([p["text"] for p in d], model_name)
        qe = embed([q["question"]], model_name)[0]
        pair = build_pair(q["qid"], de, qe, n=c["n_distractors"],
                          clustered_min=c["clustered_min"], diffuse_max=c["diffuse_max"],
                          gap_min=c["gap_min"], floor=c["floor"], mode=c["mode"], tol=c["tol"])
        if not pair:
            continue
        conditions.append({
            "qid": q["qid"], "question": q["question"], "answer": q["answer"],
            "type": q["type"], "hops": q["hops"],
            "gold": [(p["title"], p["text"]) for p in gold(q)],
            "clustered": [(d[i]["title"], d[i]["text"]) for i in pair["clustered"]],
            "diffuse": [(d[i]["title"], d[i]["text"]) for i in pair["diffuse"]],
        })
        balance.append({
            "qid": q["qid"], "coh_clustered": round(pair["coh_clustered"], 3),
            "coh_diffuse": round(pair["coh_diffuse"], 3),
            "gap": round(pair["coh_clustered"] - pair["coh_diffuse"], 3),
            "rank_gap": round(pair["rank_gap"], 3),
        })

    os.makedirs("results", exist_ok=True)
    with open("results/conditions.json", "w") as fh:
        json.dump(conditions, fh)
    pd.DataFrame(balance).to_csv("results/balance_table.csv", index=False)
    print(f"built {len(conditions)} pairs")


if __name__ == "__main__":
    main()

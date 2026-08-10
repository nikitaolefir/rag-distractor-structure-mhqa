import argparse
import gc
import json
import random
import os

import pandas as pd
import torch

from dsmhqa.config import load_config
from dsmhqa.readers import LocalReader
from dsmhqa.scoring import exact_match, token_f1
from dsmhqa.stats import mcnemar


def context(item, which, filler=0, gold_position="first", seed=20260713):
    g = [tuple(p) for p in item["gold"]]
    d = [tuple(p) for p in item[which]] + [tuple(p) for p in item.get("filler", [])[:filler]]
    if gold_position == "first":
        return g + d
    n = len(g) + len(d)
    rng = random.Random(f"{seed}:{item['qid']}")
    slots = list(range(n))
    rng.shuffle(slots)
    out = [None] * n
    for s, p in zip(sorted(slots[:len(g)]), g):
        out[s] = p
    rest = [i for i in range(n) if out[i] is None]
    rng.shuffle(rest)
    for s, p in zip(rest, d):
        out[s] = p
    return out


def contains(pred, gold):
    from dsmhqa.scoring import normalize
    g = normalize(gold)
    return int(bool(g) and g in normalize(pred))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--conditions", default="results/conditions.json")
    ap.add_argument("--reader", default=None)
    ap.add_argument("--prefix", default="")
    ap.add_argument("--out", default="results")
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--filler", type=int, default=0)
    ap.add_argument("--gold-position", choices=["first", "shuffled"], default="first")
    args = ap.parse_args()
    cfg = load_config(args.config)

    with open(args.conditions) as fh:
        conditions = json.load(fh)
    specs = cfg.get("readers")
    if args.reader:
        specs = [s for s in specs if s["name"] == args.reader]
        if not specs:
            raise ValueError(args.reader)

    items_path = os.path.join(args.out, f"{args.prefix}study1_items.csv")
    rows, summary = [], []
    done = set()
    if os.path.exists(items_path):
        prev = pd.read_csv(items_path)
        rows = prev.to_dict("records")
        done = {(r["reader"], r["qid"]) for r in rows}
        print(f"resuming: {len(done)} rows already done", flush=True)

    for spec in specs:
        reader = LocalReader(spec["name"], spec["model_id"])
        added = 0
        for n, item in enumerate(conditions):
            if (spec["name"], item["qid"]) in done:
                continue
            if args.batch and added >= args.batch:
                break
            added += 1
            ctx = dict(filler=args.filler, gold_position=args.gold_position)
            pa = reader.answer(item["question"], context(item, "clustered", **ctx))
            pb = reader.answer(item["question"], context(item, "diffuse", **ctx))
            rows.append({"reader": spec["name"], "qid": item["qid"], "dataset": item.get("dataset"),
                         "type": item["type"], "hops": item["hops"],
                         "clustered_correct": exact_match(pa, item["answer"]),
                         "diffuse_correct": exact_match(pb, item["answer"]),
                         "clustered_f1": round(token_f1(pa, item["answer"]), 4),
                         "diffuse_f1": round(token_f1(pb, item["answer"]), 4),
                         "clustered_contains": contains(pa, item["answer"]),
                         "diffuse_contains": contains(pb, item["answer"]),
                         "answer": item["answer"], "pred_clustered": pa, "pred_diffuse": pb})
            if (n + 1) % 50 == 0:
                pd.DataFrame(rows).to_csv(items_path, index=False)
                print(f"  {spec['name']} {n + 1}/{len(conditions)}", flush=True)
        pd.DataFrame(rows).to_csv(items_path, index=False)
        del reader
        gc.collect()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
        sub = [r for r in rows if r["reader"] == spec["name"]]
        r = mcnemar([x["clustered_correct"] for x in sub], [x["diffuse_correct"] for x in sub])
        summary.append({"reader": spec["name"], **r})
        print(f"{spec['name']}: clustered={r['acc_a']:.3f} diffuse={r['acc_b']:.3f} "
              f"diff={r['diff']:+.3f} ci={r['ci']} p={r['p_value']:.4g}", flush=True)

    pd.DataFrame(rows).to_csv(items_path, index=False)
    pd.DataFrame(summary).to_csv(os.path.join(args.out, f"{args.prefix}study1_mcnemar.csv"), index=False)


if __name__ == "__main__":
    main()

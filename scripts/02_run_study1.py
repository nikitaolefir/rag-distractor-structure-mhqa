import argparse
import json

import pandas as pd

from dsmhqa.config import load_config
from dsmhqa.readers import LocalReader
from dsmhqa.scoring import exact_match
from dsmhqa.stats import mcnemar


def context(item, which):
    return [tuple(p) for p in item["gold"]] + [tuple(p) for p in item[which]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)

    with open("results/conditions.json") as fh:
        conditions = json.load(fh)

    rows, summary = [], []
    for spec in cfg.get("readers"):
        reader = LocalReader(spec["name"], spec["model_id"])
        cc, dc = [], []
        for item in conditions:
            a = exact_match(reader.answer(item["question"], context(item, "clustered")), item["answer"])
            b = exact_match(reader.answer(item["question"], context(item, "diffuse")), item["answer"])
            cc.append(a)
            dc.append(b)
            rows.append({"reader": spec["name"], "qid": item["qid"], "type": item["type"],
                         "hops": item["hops"], "clustered_correct": a, "diffuse_correct": b})
        r = mcnemar(cc, dc)
        summary.append({"reader": spec["name"], **r})
        print(f"{spec['name']}: clustered={r['acc_a']:.3f} diffuse={r['acc_b']:.3f} "
              f"diff={r['diff']:+.3f} ci={r['ci']} p={r['p_value']:.4g}")

    pd.DataFrame(rows).to_csv("results/study1_items.csv", index=False)
    pd.DataFrame(summary).to_csv("results/study1_mcnemar.csv", index=False)


if __name__ == "__main__":
    main()

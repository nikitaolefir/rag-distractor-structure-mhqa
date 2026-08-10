import argparse
import json
import os
import random
import subprocess
import sys

import pandas as pd
import yaml

from dsmhqa.stats import mcnemar

GRID = [
    ("centre", {}),
    ("sim_lo_045", {"construction.sim_lo": 0.45}),
    ("sim_lo_055", {"construction.sim_lo": 0.55}),
    ("diffuse_max_030", {"construction.diffuse_max": 0.30}),
    ("gap_min_035", {"construction.gap_min": 0.35}),
    ("df_frac_0005", {"retrieval.df_frac": 0.005}),
    ("embed_bert_nli", {"embedding.model": "sentence-transformers/bert-base-nli-mean-tokens",
                        "construction.sim_lo": 0.786, "construction.diffuse_max": 0.620,
                        "construction.dup_cap": 0.940, "construction.gap_min": 0.256,
                        "construction.floor": 0.62, "retrieval.gold_dup": 0.940}),
]


def write_config(base, overrides, path):
    cfg = yaml.safe_load(open(base))
    for k, v in overrides.items():
        node = cfg
        parts = k.split(".")
        for p in parts[:-1]:
            node = node[p]
        node[parts[-1]] = v
    yaml.safe_dump(cfg, open(path, "w"), sort_keys=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--dataset", default="hotpotqa")
    ap.add_argument("--pairs", type=int, default=400)
    ap.add_argument("--reader", default="qwen2.5-7b")
    ap.add_argument("--only", default=None)
    ap.add_argument("--out", default="results/sensitivity")
    args = ap.parse_args()
    os.makedirs(f"{args.out}/configs", exist_ok=True)
    py = sys.executable
    env = dict(os.environ, PYTHONPATH=".")

    sfile = f"{args.out}/summary.csv"
    summary = pd.read_csv(sfile).to_dict("records") if os.path.exists(sfile) else []
    summary = [r for r in summary if not args.only or r["variant"] != args.only]
    for name, ov in GRID:
        if args.only and name != args.only:
            continue
        cfg_path = f"{args.out}/configs/{name}.yaml"
        write_config(args.config, ov, cfg_path)
        cond = f"{args.out}/{name}_conditions.json"
        if not os.path.exists(cond):
            print(f"[{name}] building...", flush=True)
            subprocess.run([py, "-u", "scripts/01_build_pairs.py", "--config", cfg_path,
                            "--construction", "clique", "--dataset", args.dataset,
                            "--split", "validation", "--pool", "retrieved",
                            "--prefix", f"{name}_", "--out", args.out], env=env, check=True)
        pairs = json.load(open(cond))
        if not pairs:
            print(f"[{name}] 0 pairs built — construction does not fire at these thresholds; skipping",
                  flush=True)
            summary.append({"variant": name, "override": json.dumps(ov), "pairs_built": 0,
                            "n": 0, "yield_pct": 0.0, "cohesion_gap": None,
                            "em_diff_pp": None, "em_p": None,
                            "contains_diff_pp": None, "contains_p": None})
            pd.DataFrame(summary).to_csv(f"{args.out}/summary.csv", index=False)
            continue
        sample = f"{args.out}/{name}_sample.json"
        if not os.path.exists(sample):
            random.Random(20260713).shuffle(pairs)
            json.dump(pairs[:args.pairs], open(sample, "w"))
        print(f"[{name}] {len(pairs)} pairs built, running reader on {args.pairs}", flush=True)
        subprocess.run([py, "-u", "scripts/02_run_study1.py", "--config", cfg_path,
                        "--conditions", sample, "--reader", args.reader,
                        "--prefix", f"{name}_", "--out", args.out], env=env, check=True)
        items = pd.read_csv(f"{args.out}/{name}_study1_items.csv")
        bal = pd.read_csv(f"{args.out}/{name}_balance_table.csv")
        r = mcnemar(items.clustered_correct, items.diffuse_correct)
        rc = mcnemar(items.clustered_contains, items.diffuse_contains)
        summary.append({"variant": name, "override": json.dumps(ov), "pairs_built": len(pairs),
                        "n": r["n"], "yield_pct": round(100 * len(pairs) / 7405, 1),
                        "cohesion_gap": round((bal.coh_clustered - bal.coh_diffuse).mean(), 3),
                        "em_diff_pp": round(r["diff"] * 100, 1), "em_p": round(r["p_value"], 4),
                        "contains_diff_pp": round(rc["diff"] * 100, 1),
                        "contains_p": round(rc["p_value"], 4)})
        pd.DataFrame(summary).to_csv(f"{args.out}/summary.csv", index=False)
        print(pd.DataFrame(summary).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()

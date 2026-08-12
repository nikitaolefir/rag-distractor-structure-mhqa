import argparse

import pandas as pd

from dsmhqa.config import load_config
from dsmhqa.nested import fit_nested

BLOCKS = [
    ("recall", ["recall_at_k"]),
    ("position", ["gold_min_rank", "gold_mean_rank"]),
    ("difficulty", ["avg_idf", "q_len"]),
    ("structure", ["density", "n_communities", "modularity", "largest_cc_frac",
                   "q_mean_dist", "q_bridge", "q_connected", "n_q_nodes"]),
    ("answer_aware", ["answer_perplexity", "ans_q_sim", "ans_ctx_max", "ans_ctx_mean",
                      "ans_ctx_top_rank", "ans_grounded", "ans_len"]),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--features", required=True, nargs="+")
    ap.add_argument("--outcome", default="correct")
    ap.add_argument("--out", default="results/study2_nested.csv")
    args = ap.parse_args()
    load_config(args.config)

    df = pd.concat([pd.read_csv(f) for f in args.features], ignore_index=True)
    print(f"{len(df)} rows | {df.dataset.value_counts().to_dict()} | "
          f"outcome={args.outcome} positive rate {df[args.outcome].mean():.3f}")
    print(f"recall_at_k: {df.recall_at_k.nunique()} distinct values, mean {df.recall_at_k.mean():.3f}")
    rows = fit_nested(df, args.outcome, BLOCKS)
    out = pd.DataFrame(rows)
    out.to_csv(args.out, index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()

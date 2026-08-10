import argparse
import json
import re

import numpy as np
import pandas as pd
from scipy.stats import norm

from dsmhqa.stats import mcnemar

METRICS = ["exact match", "token-F1>0.5", "containment"]


def arms(df, metric):
    if metric == "exact match":
        return df.clustered_correct, df.diffuse_correct
    if metric == "containment":
        return df.clustered_contains, df.diffuse_contains
    return (df.clustered_f1 > 0.5).astype(int), (df.diffuse_f1 > 0.5).astype(int)


def row(df, metric, label, facet=""):
    a, b = arms(df, metric)
    r = mcnemar(a, b)
    disc = float((np.asarray(a) != np.asarray(b)).mean())
    mde = (norm.ppf(0.975) + norm.ppf(0.8)) * np.sqrt(disc / max(len(df), 1)) * 100
    return {"facet": facet, "level": label, "metric": metric, "n": r["n"],
            "clustered": round(r["acc_a"], 3), "diffuse": round(r["acc_b"], 3),
            "diff_pp": round(r["diff"] * 100, 1),
            "ci_lo": round(r["ci"][0] * 100, 1), "ci_hi": round(r["ci"][1] * 100, 1),
            "p": round(r["p_value"], 4), "discordant_pct": round(disc * 100, 1),
            "mde_pp": round(mde, 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", default="results/clean_study1_items.csv")
    ap.add_argument("--conditions", default="results/clean_conditions.json")
    ap.add_argument("--balance", default="results/clean_balance_table.csv")
    ap.add_argument("--out", default="results/final_study1.csv")
    ap.add_argument("--exclude-qids", default=None)
    args = ap.parse_args()

    items = pd.read_csv(args.items)
    if args.exclude_qids:
        items = items[~items.qid.isin(set(json.load(open(args.exclude_qids))))]
    cond = {i["qid"]: i for i in json.load(open(args.conditions))}
    bal = pd.read_csv(args.balance).set_index("qid")

    def norm_txt(s):
        return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", str(s).lower())).strip()

    leak = {}
    for q, it in cond.items():
        a = norm_txt(it["answer"])
        c = any(a in norm_txt(x) for _, x in it["clustered"])
        d = any(a in norm_txt(x) for _, x in it["diffuse"])
        leak[q] = (c != d)

    out = []
    for reader, g in items.groupby("reader"):
        g = g.copy()
        g["dataset"] = g.qid.map(lambda x: cond[x]["dataset"])
        g["cgap"] = g.qid.map(lambda x: bal.loc[x, "coh_clustered"] - bal.loc[x, "coh_diffuse"])
        g["gent"] = g.qid.map(lambda x: bal.loc[x, "gent_gap"])
        g["leak"] = g.qid.map(leak)
        for m in METRICS:
            out.append({"reader": reader, **row(g, m, "all", "primary")})
        for v, s in g.groupby("dataset"):
            out.append({"reader": reader, **row(s, "exact match", v, "dataset")})
        for v, s in g.groupby("hops"):
            out.append({"reader": reader, **row(s, "exact match", f"{v} hops", "hops")})
        for v, s in g.dropna(subset=["type"]).groupby("type"):
            out.append({"reader": reader, **row(s, "exact match", v, "type")})
        for lbl, s in [("cohesion gap >= 0.20", g[g.cgap >= 0.20]),
                       ("entity-balanced (gent <= 0.34)", g[g.gent <= 0.34]),
                       ("no asymmetric answer leak", g[~g.leak])]:
            out.append({"reader": reader, **row(s, "exact match", lbl, "control")})

    df = pd.DataFrame(out)
    df.to_csv(args.out, index=False)
    for facet in ["primary", "control", "dataset", "hops", "type"]:
        sub = df[df.facet == facet]
        print(f"\n=== {facet} ===")
        print(sub[["reader", "level", "metric", "n", "clustered", "diffuse", "diff_pp",
                   "ci_lo", "ci_hi", "p", "mde_pp"]].to_string(index=False))
    print(f"\n-> {args.out}")


if __name__ == "__main__":
    main()

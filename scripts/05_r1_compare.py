import json

import pandas as pd

from dsmhqa.stats import mcnemar


def row(d, construction, sample):
    r = mcnemar(d.clustered_correct, d.diffuse_correct)
    return {"construction": construction, "sample": sample, "n": r["n"],
            "clustered": round(r["acc_a"], 3), "diffuse": round(r["acc_b"], 3),
            "diff_pp": round(r["diff"] * 100, 1),
            "ci_lo_pp": round(r["ci"][0] * 100, 1), "ci_hi_pp": round(r["ci"][1] * 100, 1),
            "p": round(r["p_value"], 4)}


def main():
    naive = pd.read_csv("results/r1_naive_study1_items.csv")
    clique = pd.read_csv("results/study1_items_qwen_v2.csv")
    orig = pd.read_csv("results/study1_items_qwen_oldconstruction.csv")
    shared = sorted(set(naive.qid) & set(clique.qid))

    out = [
        row(naive[naive.qid.isin(shared)], "naive", f"shared (n={len(shared)})"),
        row(clique[clique.qid.isin(shared)], "clique", f"shared (n={len(shared)})"),
        row(orig, "naive", "own domain (original run)"),
        row(clique, "clique", "own domain"),
        row(orig[~orig.qid.isin(shared)], "naive", "naive-only questions"),
        row(clique[~clique.qid.isin(shared)], "clique", "clique-only questions"),
    ]
    tab = pd.DataFrame(out)
    tab.to_csv("results/r1_comparison.csv", index=False)
    print(tab.to_string(index=False))

    bn = pd.read_csv("results/r1_naive_balance_table.csv").set_index("qid")
    bc = pd.read_csv("results/balance_table.csv").set_index("qid")
    bal = []
    for name, b in [("naive", bn.loc[shared]), ("clique", bc.loc[shared])]:
        bal.append({"construction": name, "n": len(b),
                    "coh_clustered": round(b.coh_clustered.mean(), 3),
                    "coh_diffuse": round(b.coh_diffuse.mean(), 3),
                    "gold_sim_clustered": round(b.gold_clustered.mean(), 3),
                    "gold_sim_diffuse": round(b.gold_diffuse.mean(), 3),
                    "gold_sim_gap": round(b.gold_clustered.mean() - b.gold_diffuse.mean(), 3),
                    "rank_gap": round(b.rank_gap.mean(), 3)})
    balance = pd.DataFrame(bal)
    balance.to_csv("results/r1_balance_shared.csv", index=False)
    print()
    print(balance.to_string(index=False))

    cn = json.load(open("results/r1_naive_conditions.json"))
    cc = json.load(open("results/conditions.json"))
    y = pd.DataFrame([{"dataset": i["dataset"], "construction": "naive"} for i in cn]
                     + [{"dataset": i["dataset"], "construction": "clique"} for i in cc])
    yields = y.value_counts().unstack(fill_value=0)
    yields.to_csv("results/r1_yields.csv")
    print()
    print(yields.to_string())


if __name__ == "__main__":
    main()

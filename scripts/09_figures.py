import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm

from dsmhqa.stats import mcnemar

plt.rcParams.update({"font.family": "sans-serif",
                     "font.sans-serif": ["Helvetica", "Arial"],
                     "pdf.fonttype": 42})

ACCENT = "#233C69"
GREY = "#5A5A5A"
BAND = "#D9D9D9"
METRICS = ["exact match", "token-F1>0.5", "containment"]
READERS = [("qwen2.5-7b", "Qwen2.5-7B"), ("mistral-7b-instruct", "Mistral-7B")]


def arms(df, metric):
    if metric == "exact match":
        return df.clustered_correct, df.diffuse_correct
    if metric == "containment":
        return df.clustered_contains, df.diffuse_contains
    return (df.clustered_f1 > 0.5).astype(int), (df.diffuse_f1 > 0.5).astype(int)


def cell_rows(items, excluded, label):
    df = pd.read_csv(items)
    df = df[~df.qid.isin(excluded)]
    out = []
    for key, name in READERS:
        g = df[df.reader == key]
        for m in METRICS:
            a, b = arms(g, m)
            r = mcnemar(a, b)
            disc = float((np.asarray(a) != np.asarray(b)).mean())
            mde = (norm.ppf(0.975) + norm.ppf(0.8)) * np.sqrt(disc / len(g)) * 100
            out.append({"cell": label, "reader": name, "metric": m,
                        "diff": r["diff"] * 100, "lo": r["ci"][0] * 100,
                        "hi": r["ci"][1] * 100, "p": r["p_value"], "mde": mde})
    return out


def forest(rows, path):
    fig, ax = plt.subplots(figsize=(6.06, 5.3))
    pos = [i if i < 6 else i + 1.4 for i in range(len(rows))]
    for r, p in zip(rows, pos):
        ax.add_patch(plt.Rectangle((-r["mde"], p - 0.32), 2 * r["mde"], 0.64,
                                   facecolor=BAND, edgecolor="none", zorder=0))
        ax.plot([r["lo"], r["hi"]], [p, p], color=ACCENT, lw=2, solid_capstyle="round", zorder=2)
        ax.plot([r["diff"]], [p], "o", ms=6, color=ACCENT, zorder=3)
    ax.axvline(0, color=GREY, lw=1, zorder=1)
    ax.set_yticks(pos)
    ax.set_yticklabels([f'{r["reader"]}, {r["metric"]}' for r in rows], fontsize=9)
    ax.set_xlabel("clustered − diffuse (percentage points)", fontsize=10)
    ax.invert_yaxis()
    ax.set_ylim(pos[-1] + 0.8, -1.6)
    ax.axhline(6.05, color="#BFBFBF", lw=0.6)
    ax.text(0.0, -1.2, "Condition A: five passages, evidence first",
            fontsize=9, color=GREY, ha="left")
    ax.text(0.0, 6.55, "Condition C: ten passages, evidence shuffled",
            fontsize=9, color=GREY, ha="left")
    handles = [plt.Line2D([], [], color=ACCENT, lw=2, marker="o", ms=6),
               plt.Rectangle((0, 0), 1, 1, facecolor=BAND, edgecolor="none")]
    ax.legend(handles, ["estimate and 95% CI", "effect detectable at 80% power"],
              frameon=False, fontsize=9, loc="upper center",
              bbox_to_anchor=(0.5, 1.12), ncol=2)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GREY)
    ax.tick_params(colors=GREY, labelsize=9)
    for lab in ax.get_yticklabels():
        lab.set_color("black")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def sensitivity(summary, path):
    d = pd.read_csv(summary)
    names = {"centre": "centre (as reported)", "sim_lo_045": "sim_lo 0.45",
             "sim_lo_055": "sim_lo 0.55", "diffuse_max_030": "diffuse_max 0.30",
             "gap_min_035": "gap_min 0.35", "df_frac_0005": "df_frac 0.0005",
             "embed_bert_nli": "alternative embedding"}
    d["label"] = d.variant.map(names).fillna(d.variant)
    y = np.arange(len(d))[::-1]
    fig, ax = plt.subplots(figsize=(6.06, 3.4))
    ax.axvline(0, color=GREY, lw=1)
    ax.plot(d.contains_diff_pp, y, "o", ms=7, color=ACCENT, label="containment")
    ax.plot(d.em_diff_pp, y, "s", ms=6, mfc="white", mec=GREY, mew=1.4, label="exact match")
    ax.set_yticks(y)
    ax.set_yticklabels(d.label, fontsize=9)
    ax.set_xlabel("clustered − diffuse (percentage points)", fontsize=10)
    ax.legend(frameon=False, fontsize=9, loc="upper center",
              bbox_to_anchor=(0.5, 1.14), ncol=2)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GREY)
    ax.tick_params(colors=GREY, labelsize=9)
    for lab in ax.get_yticklabels():
        lab.set_color("black")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def nested(em, contains, path):
    a = pd.read_csv(em).set_index("model")
    b = pd.read_csv(contains).set_index("model")
    blocks = ["recall", "position", "difficulty", "structure"]
    labels = ["recall", "+ position", "+ difficulty", "+ structure"]
    x = np.arange(len(blocks) + 1)
    w = 0.36
    fig, ax = plt.subplots(figsize=(6.06, 3.7))
    ax.bar(x[:-1] - w / 2, [a.loc[m, "auc"] for m in blocks], w, color=ACCENT, label="exact match")
    ax.bar(x[:-1] + w / 2, [b.loc[m, "auc"] for m in blocks], w, color="#9FB0CC",
           label="containment")
    ax.bar(x[-1] - w / 2, a.loc["answer_aware", "auc"], w, color=ACCENT, alpha=0.45,
           hatch="///", edgecolor="white")
    ax.bar(x[-1] + w / 2, b.loc["answer_aware", "auc"], w, color="#9FB0CC", alpha=0.6,
           hatch="///", edgecolor="white")
    for dx, v in [(-w / 2, a.loc["answer_aware", "auc"]), (w / 2, b.loc["answer_aware", "auc"])]:
        ax.text(x[-1] + dx, v + 0.006, f"{v:.3f}", ha="center", fontsize=8, color="black")
    ax.annotate("88% of this gap\nis answer length", xy=(x[-1] - w / 2, a.loc["answer_aware", "auc"]),
                xytext=(x[-1] - 1.05, 0.905), fontsize=8, color=GREY, ha="left",
                arrowprops=dict(arrowstyle="-", color=GREY, lw=0.8))
    ax.set_xticks(x)
    ax.set_xticklabels(labels + ["+ answer-aware\n(not available\nat retrieval time)"], fontsize=9)
    ax.set_ylim(0.5, 0.97)
    ax.set_ylabel("AUC", fontsize=10)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GREY)
    ax.tick_params(colors=GREY, labelsize=9)
    for i, m in enumerate(blocks):
        ax.text(x[i] - w / 2, a.loc[m, "auc"] + 0.006, f'{a.loc[m, "auc"]:.3f}',
                ha="center", fontsize=8, color="black")
        ax.text(x[i] + w / 2, b.loc[m, "auc"] + 0.006, f'{b.loc[m, "auc"]:.3f}',
                ha="center", fontsize=8, color="black")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell-a", default="results/s1_study1_items.csv")
    ap.add_argument("--cell-c", default="results/r3c_study1_items.csv")
    ap.add_argument("--exclude-qids", default="results/s1_excluded_qids.json")
    ap.add_argument("--sensitivity", default="results/sensitivity/summary.csv")
    ap.add_argument("--nested-em", default="results/study2_nested_aa_correct.csv")
    ap.add_argument("--nested-contains", default="results/study2_nested_aa_contains.csv")
    ap.add_argument("--out", default="figures")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    excluded = set(json.load(open(args.exclude_qids)))
    rows = cell_rows(args.cell_a, excluded, "A") + cell_rows(args.cell_c, excluded, "C")
    forest(rows, os.path.join(args.out, "forest_study1.pdf"))
    sensitivity(args.sensitivity, os.path.join(args.out, "sensitivity.pdf"))
    nested(args.nested_em, args.nested_contains, os.path.join(args.out, "auc_nested.pdf"))
    print(f"-> {args.out}/forest_study1.pdf, sensitivity.pdf, auc_nested.pdf")


if __name__ == "__main__":
    main()

import argparse
import json
import os

import pandas as pd

from dsmhqa.report import METRICS, READERS, cell_rows, load_items, row

FACETS = [("dataset", {"hotpotqa": "HotpotQA", "2wiki": "2WikiMultiHopQA", "musique": "MuSiQue"}),
          ("hops", None), ("type", None)]
TYPES = {"bridge": "bridge", "comparison": "comparison", "compositional": "compositional",
         "bridge_comparison": "bridge-comparison", "inference": "inference"}


def fmt(r):
    return (f'${r["clustered"]:.3f}$ & ${r["diffuse"]:.3f}$ & ${r["diff"]:+.1f}$ & '
            f'$({r["lo"]:+.1f},\\,{r["hi"]:+.1f})$ & ${r["p"]:.3f}$ & ${r["mde"]:.2f}$')


def grid_table(rows, path):
    lines = [r"\begin{tabular}{llrrrcrr}", r"\toprule",
             r"Reader & Measure & Clustered & Diffuse & $\Delta$ & 95\% CI & $p$ & MDE \\"]
    for cell, title in [("A", "Condition A: five passages, supporting evidence first"),
                        ("C", "Condition C: ten passages, supporting evidence shuffled")]:
        lines += [r"\midrule", rf"\multicolumn{{8}}{{l}}{{\emph{{{title}}}}}\\"]
        for r in [x for x in rows if x["cell"] == cell]:
            metric = r["metric"].replace(">", "$>$")
            lines.append(f'{r["reader"]} & {metric} & {fmt(r)} \\\\')
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(path, "w").write("\n".join(lines) + "\n")


def slice_table(items, conditions, reader_key, path, metric="exact match"):
    g = items[items.reader == reader_key].copy()
    g["dataset"] = g.qid.map(lambda x: conditions[x]["dataset"])
    lines = [r"\begin{tabular}{llrrcrr}", r"\toprule",
             r"Facet & Slice & $n$ & $\Delta$ & 95\% CI & $p$ & MDE \\"]
    for facet, names in FACETS:
        lines.append(r"\midrule")
        sub = g.dropna(subset=[facet])
        for value, s in sub.groupby(facet):
            label = (names or TYPES).get(value, str(value))
            if facet == "hops":
                label = f"{int(value)} hops"
            r = row(s, metric)
            lines.append(f'{facet} & {label} & ${r["n"]}$ & ${r["diff"]:+.1f}$ & '
                         f'$({r["lo"]:+.1f},\\,{r["hi"]:+.1f})$ & ${r["p"]:.3f}$ & '
                         f'${r["mde"]:.2f}$ \\\\')
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(path, "w").write("\n".join(lines) + "\n")


def nested_table(em, contains, path):
    a = pd.read_csv(em).set_index("model")
    b = pd.read_csv(contains).set_index("model")
    names = {"recall": "retrieval recall", "position": "positions of the evidence",
             "difficulty": "question difficulty", "structure": "graph structure"}
    lines = [r"\begin{tabular}{llrrrr}", r"\toprule",
             r"Block added & Features & AUC (EM) & $p$ (EM) & AUC (cont.) & $p$ (cont.) \\",
             r"\midrule"]
    prev = 0
    for m, label in names.items():
        k = int(a.loc[m, "k"])
        pe = "---" if m == "recall" else f'${a.loc[m, "lrt_p"]:.2g}$'
        pc = "---" if m == "recall" else f'${b.loc[m, "lrt_p"]:.2g}$'
        lines.append(f'{label} & ${k - prev}$ & ${a.loc[m, "auc"]:.3f}$ & {pe} & '
                     f'${b.loc[m, "auc"]:.3f}$ & {pc} \\\\')
        prev = k
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(path, "w").write("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell-a", default="results/s1_study1_items.csv")
    ap.add_argument("--cell-c", default="results/r3c_study1_items.csv")
    ap.add_argument("--conditions", default="results/study1_conditions.json")
    ap.add_argument("--exclude-qids", default="results/s1_excluded_qids.json")
    ap.add_argument("--nested-em", default="results/study2_nested_em.csv")
    ap.add_argument("--nested-contains", default="results/study2_nested_contains.csv")
    ap.add_argument("--out", default="tables")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    excluded = set(json.load(open(args.exclude_qids)))
    a = load_items(args.cell_a, excluded)
    c = load_items(args.cell_c, excluded)
    cond = {i["qid"]: i for i in json.load(open(args.conditions))}

    grid_table(cell_rows(a, "A") + cell_rows(c, "C"), os.path.join(args.out, "s1_grid.tex"))
    for key, _ in READERS:
        for metric, tag in [("exact match", "em"), ("containment", "contains")]:
            slice_table(a, cond, key, os.path.join(args.out, f"s3_slices_{key}_{tag}.tex"),
                        metric=metric)
    nested_table(args.nested_em, args.nested_contains, os.path.join(args.out, "s2_nested.tex"))
    print(f"-> {args.out}/s1_grid.tex, s3_slices_*.tex, s2_nested.tex")


if __name__ == "__main__":
    main()

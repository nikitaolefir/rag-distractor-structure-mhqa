import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from dsmhqa.stats import mcnemar

plt.rcParams.update({"font.family": "sans-serif",
                     "font.sans-serif": ["Helvetica", "Arial"],
                     "pdf.fonttype": 42})

ACCENT = "#233C69"
GREY = "#5A5A5A"
LIGHT = "#B8C2D4"


def curve(df, steps):
    out = []
    for n in steps:
        g = df.iloc[:n]
        r = mcnemar(g.clustered_correct, g.diffuse_correct)
        out.append((n, r["diff"] * 100, r["p_value"]))
    return pd.DataFrame(out, columns=["n", "diff", "p"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", default="results/s1_study1_items.csv")
    ap.add_argument("--reader", default="qwen2.5-7b")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out", default="figures/subsample.pdf")
    args = ap.parse_args()

    d = pd.read_csv(args.items)
    d = d[d.reader == args.reader].reset_index(drop=True)
    steps = list(range(100, len(d) + 1, 50))
    ordered = curve(d, steps)
    randoms = [curve(d.sample(frac=1, random_state=s).reset_index(drop=True), steps)
               for s in range(args.seeds)]
    full = ordered.iloc[-1]["diff"]

    fig, ax = plt.subplots(figsize=(6.06, 3.6))
    ax.axhline(0, color=GREY, lw=1)
    for i, r in enumerate(randoms):
        ax.plot(r.n, r["diff"], color=LIGHT, lw=1.2,
                label="random order (5 draws)" if not i else None)
    ax.plot(ordered.n, ordered["diff"], color=ACCENT, lw=2, label="identifier order")
    sig = ordered[ordered.p < 0.05]
    ax.plot(sig.n, sig["diff"], "o", ms=5, color=ACCENT, mec="white", mew=0.8,
            label="$p<0.05$ in identifier order")
    ax.set_xlabel("pairs analysed", fontsize=10)
    ax.set_ylabel("clustered − diffuse (pp)", fontsize=10)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GREY)
    ax.tick_params(colors=GREY, labelsize=9)
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out)
    plt.close(fig)

    for n in [100, 200, 400, 600, 900, 1200]:
        r = ordered[ordered.n == n].iloc[0]
        print(f"identifier order n={n:5d} diff={r['diff']:+.1f} p={r['p']:.4f}")
    worst = [r[r.n <= 600].p.min() for r in randoms]
    print("random order, min p at n<=600 per seed:", " ".join(f"{p:.3f}" for p in worst))
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()

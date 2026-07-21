import argparse

import numpy as np
from scipy.stats import norm


def n_pairs(delta, disc, alpha=0.05, power=0.8):
    za = norm.ppf(1 - alpha / 2)
    zb = norm.ppf(power)
    return (za * np.sqrt(disc) + zb * np.sqrt(disc - delta ** 2)) ** 2 / delta ** 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--power", type=float, default=0.8)
    ap.add_argument("--deltas", type=float, nargs="+", default=[0.02, 0.03, 0.05])
    ap.add_argument("--disc", type=float, nargs="+", default=[0.10, 0.20, 0.30])
    args = ap.parse_args()
    print(f"alpha={args.alpha} power={args.power}")
    print("delta\\disc " + " ".join(f"{d:>8.2f}" for d in args.disc))
    for delta in args.deltas:
        row = []
        for disc in args.disc:
            if disc <= delta ** 2:
                row.append("     n/a")
            else:
                n = int(np.ceil(n_pairs(delta, disc, args.alpha, args.power)))
                row.append(f"{n:>8d}")
        print(f"{delta:>9.2f} " + " ".join(row))


if __name__ == "__main__":
    main()

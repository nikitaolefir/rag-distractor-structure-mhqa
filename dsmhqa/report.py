import numpy as np
import pandas as pd
from scipy.stats import norm

from dsmhqa.stats import mcnemar

METRICS = ["exact match", "token-F1>0.5", "containment"]
READERS = [("qwen2.5-7b", "Qwen2.5-7B"), ("mistral-7b-instruct", "Mistral-7B")]


def arms(df, metric):
    if metric == "exact match":
        return df.clustered_correct, df.diffuse_correct
    if metric == "containment":
        return df.clustered_contains, df.diffuse_contains
    return (df.clustered_f1 > 0.5).astype(int), (df.diffuse_f1 > 0.5).astype(int)


def row(df, metric):
    a, b = arms(df, metric)
    r = mcnemar(a, b)
    disc = float((np.asarray(a) != np.asarray(b)).mean())
    return {"n": r["n"], "clustered": r["acc_a"], "diffuse": r["acc_b"],
            "diff": r["diff"] * 100, "lo": r["ci"][0] * 100, "hi": r["ci"][1] * 100,
            "p": r["p_value"],
            "mde": (norm.ppf(0.975) + norm.ppf(0.8)) * np.sqrt(disc / max(len(df), 1)) * 100}


def load_items(path, excluded):
    df = pd.read_csv(path)
    return df[~df.qid.isin(excluded)]


def cell_rows(items, label):
    out = []
    for key, name in READERS:
        g = items[items.reader == key]
        for m in METRICS:
            out.append({"cell": label, "reader": name, "metric": m, **row(g, m)})
    return out

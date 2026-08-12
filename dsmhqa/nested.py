import numpy as np
from scipy.stats import chi2
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dsmhqa.stats import delong


def _loglik(X, y):
    m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, C=1e6))
    m.fit(X, y)
    p = np.clip(m.predict_proba(X)[:, 1], 1e-12, 1 - 1e-12)
    return float(np.sum(y * np.log(p) + (1 - y) * np.log(1 - p)))


def _cv_scores(X, y, seeds):
    out = []
    for s in seeds:
        est = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
        cv = StratifiedKFold(5, shuffle=True, random_state=s)
        out.append(cross_val_predict(est, X, y, cv=cv, method="predict_proba")[:, 1])
    return out


def fit_nested(df, outcome, blocks, seeds=(0, 1, 2, 3, 4)):
    y = df[outcome].to_numpy().astype(int)
    cols, rows = [], []
    prev_ll, prev_k, prev_scores = None, 0, None
    for name, block in blocks:
        use = [c for c in block if df[c].nunique() > 1]
        dropped = [c for c in block if c not in use]
        cols = cols + use
        X = df[cols].to_numpy(dtype=float)
        ll = _loglik(X, y)
        scores = _cv_scores(X, y, seeds)
        row = {"model": name, "k": len(cols), "dropped_constant": ",".join(dropped),
               "auc": float(np.mean([roc_auc_score(y, s) for s in scores])),
               "auc_sd": float(np.std([roc_auc_score(y, s) for s in scores])),
               "logloss": float(np.mean([log_loss(y, s, labels=[0, 1]) for s in scores]))}
        if prev_ll is not None:
            dk = len(cols) - prev_k
            stat = 2 * (ll - prev_ll)
            row["lrt_chi2"] = float(stat)
            row["lrt_df"] = int(dk)
            row["lrt_p"] = float(chi2.sf(stat, dk)) if dk > 0 else 1.0
            d = [delong(y, p, s)["delta"] for p, s in zip(prev_scores, scores)]
            row["delta_auc"] = float(np.mean(d))
            row["delta_auc_lo"] = float(np.min(d))
            row["delta_auc_hi"] = float(np.max(d))
        rows.append(row)
        prev_ll, prev_k, prev_scores = ll, len(cols), scores
    return rows

import numpy as np

from dsmhqa.stats import auc_variance, delong, mcnemar


def test_mcnemar_no_difference():
    r = mcnemar([1, 1, 0, 0, 1], [1, 1, 0, 0, 1])
    assert r["diff"] == 0.0
    assert r["p_value"] == 1.0


def test_mcnemar_all_discordant():
    r = mcnemar([0, 0, 0, 0, 0], [1, 1, 1, 1, 1])
    assert r["b_only"] == 5
    assert r["diff"] == -1.0
    assert r["p_value"] < 0.1


def test_auc_variance_range():
    y = np.array([0, 0, 0, 1, 1, 1, 1, 0, 1, 0])
    auc, var = auc_variance(y, np.linspace(0, 1, len(y)))
    assert 0.0 <= auc <= 1.0 and var >= 0.0


def test_delong_identical():
    y = np.array([0, 1, 0, 1, 1, 0, 1, 0])
    s = np.array([0.1, 0.9, 0.2, 0.8, 0.7, 0.3, 0.6, 0.4])
    r = delong(y, s, s)
    assert abs(r["delta"]) < 1e-9
    assert r["p_value"] == 1.0

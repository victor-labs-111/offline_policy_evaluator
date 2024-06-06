import math

import numpy as np

Z = 1.959963984540054


def naive(r):
    return np.mean(r)


def ips(w, r):
    w, r = np.asarray(w, float), np.asarray(r, float)
    # average over ALL logged rows. dropping w = 0 rows (what I did before)
    # changes the denominator and breaks unbiasedness: zero-weight rows are
    # rounds where the target would have done something else, they count as 0
    return np.mean(w * r)


def snips(w, r):
    w, r = np.asarray(w, float), np.asarray(r, float)
    return np.sum(w * r) / np.sum(w)


def ess(w):
    w = np.asarray(w, float)
    return np.sum(w) ** 2 / np.sum(w ** 2)


def ips_ci(w, r):
    """normal ci from the per-row terms w*r"""
    x = np.asarray(w, float) * np.asarray(r, float)
    m, se = x.mean(), x.std(ddof=1) / math.sqrt(len(x))
    return m - Z * se, m + Z * se, se


def snips_ci(w, r):
    """delta method: se = sqrt(sum w^2 (r - V)^2) / sum w"""
    w, r = np.asarray(w, float), np.asarray(r, float)
    v = snips(w, r)
    se = math.sqrt(np.sum(w ** 2 * (r - v) ** 2)) / w.sum()
    return v - Z * se, v + Z * se, se

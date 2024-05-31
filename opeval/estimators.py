import numpy as np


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

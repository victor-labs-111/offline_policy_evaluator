import numpy as np


def naive(r):
    return np.mean(r)


def ips(w, r):
    w, r = np.asarray(w, float), np.asarray(r, float)
    # only rows where the target could have picked the logged action
    keep = w > 0
    return np.mean(w[keep] * r[keep])


def snips(w, r):
    w, r = np.asarray(w, float), np.asarray(r, float)
    return np.sum(w * r) / np.sum(w)


def ess(w):
    w = np.asarray(w, float)
    return np.sum(w) ** 2 / np.sum(w ** 2)

"""Off-policy value estimators for logged bandit data.

For each logged round i: action a_i, reward r_i, logging probability
p_i = pi_0(a_i | x_i) and target probability q_i = pi(a_i | x_i).

    w_i   = q_i / p_i
    naive = mean(r)                      (value of the LOGGING policy, ignores the change)
    IPS   = mean(w * r)
    SNIPS = sum(w * r) / sum(w)
    ESS   = (sum w)^2 / sum(w^2)

Edge cases (flagged, never silently turned into numbers):
  * p_i <= 0 for a logged action  -> the log is inconsistent, raise
  * sum(w) == 0 (all-zero weights) -> SNIPS and ESS undefined (nan + flag);
    IPS is 0, which only says "target never takes a logged action"
  * support failure: the target puts mass on (x, a) where the logging policy
    has probability 0. Logged rows can't show this (such actions are never
    logged), so it needs the logging distribution over ALL actions, see
    `support_gap`.
"""
import math

import numpy as np

Z = 1.959963984540054  # 97.5% normal quantile


class UndefinedEstimate(Warning):
    pass


def importance_weights(target_prob, logging_prob):
    q = np.asarray(target_prob, dtype=float)
    p = np.asarray(logging_prob, dtype=float)
    if q.shape != p.shape:
        raise ValueError("target and logging probabilities must have the same shape")
    if np.any(p <= 0):
        raise ValueError("logged action with logging probability <= 0: ratio undefined")
    if np.any((q < 0) | (q > 1)) or np.any(p > 1):
        raise ValueError("probabilities must be in [0, 1]")
    return q / p


def clip(w, max_weight):
    """min(w, M). M = inf means no clipping."""
    return np.minimum(np.asarray(w, float), max_weight)


def naive(r):
    return float(np.mean(r))


def ips(w, r):
    w, r = np.asarray(w, float), np.asarray(r, float)
    return float(np.mean(w * r))


def snips(w, r):
    w, r = np.asarray(w, float), np.asarray(r, float)
    s = w.sum()
    if s == 0:
        return math.nan
    return float((w * r).sum() / s)


def ess(w):
    w = np.asarray(w, float)
    s2 = (w ** 2).sum()
    if s2 == 0:
        return math.nan
    return float(w.sum() ** 2 / s2)


def ips_ci(w, r):
    """normal CI from the per-round terms w*r (iid rounds)"""
    x = np.asarray(w, float) * np.asarray(r, float)
    m, se = x.mean(), x.std(ddof=1) / math.sqrt(len(x))
    return float(m - Z * se), float(m + Z * se), float(se)


def snips_ci(w, r):
    """delta-method CI: se = sqrt(sum w^2 (r - V)^2) / sum w"""
    w, r = np.asarray(w, float), np.asarray(r, float)
    v = snips(w, r)
    if math.isnan(v):
        return math.nan, math.nan, math.nan
    se = math.sqrt(np.sum(w ** 2 * (r - v) ** 2)) / w.sum()
    return float(v - Z * se), float(v + Z * se), float(se)


def summary(w, r):
    """all estimates + diagnostics for one log, with flags instead of exceptions"""
    w, r = np.asarray(w, float), np.asarray(r, float)
    flags = []
    if w.sum() == 0:
        flags.append("all_zero_weights")
    out = {"n": len(w), "naive": naive(r), "ips": ips(w, r), "snips": snips(w, r), "ess": ess(w),
           "max_weight": float(w.max()) if len(w) else math.nan, "mean_weight": float(w.mean()) if len(w) else math.nan}
    out["ips_ci"] = ips_ci(w, r)[:2] if len(w) > 1 else (math.nan, math.nan)
    out["snips_ci"] = snips_ci(w, r)[:2]
    out["flags"] = flags
    return out


def support_gap(target_dist, logging_dist, tol=0.0):
    """target probability mass sitting on actions the logging policy never takes.

    target_dist, logging_dist: arrays [..., n_actions] of probabilities.
    Returns the mean (over contexts) of sum_a pi(a|x) * 1[pi_0(a|x) <= tol].
    0 means full support; anything > 0 means IPS is biased (that mass is invisible).
    """
    t = np.asarray(target_dist, float)
    l = np.asarray(logging_dist, float)
    return float(np.mean(np.sum(t * (l <= tol), axis=-1)))

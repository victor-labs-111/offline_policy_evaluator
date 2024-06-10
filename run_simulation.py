"""Repeated simulations with known target value: naive vs IPS vs SNIPS vs
clipped IPS at several exploration levels.

    python run_simulation.py

Clipping: the cap M for each exploration level is chosen on DEVELOPMENT
simulations (seeds 0..199) by RMSE, then everything is reported on fresh TEST
simulations (seeds 100000..100999). Writes results/sim_*.csv.
"""
import math
from pathlib import Path

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from opeval.estimators import clip, ess, importance_weights, ips, ips_ci, naive, snips, snips_ci  # noqa: E402
from opeval.simulate import Bandit  # noqa: E402

EPS = [1.0, 0.3, 0.1, 0.03]
N_ROUNDS = 5000
DEV_SEEDS = range(0, 200)
TEST_SEEDS = range(100_000, 101_000)
CAPS = [math.inf, 1000, 300, 100, 50, 20, 10, 5, 2]
OUT = Path("results")


def one_run(bandit, seed, caps):
    d = bandit.log(N_ROUNDS, np.random.default_rng(seed))
    w, r = importance_weights(d["q"], d["p"]), d["reward"]
    row = {"seed": seed, "naive": naive(r), "ips": ips(w, r), "snips": snips(w, r), "ess": ess(w), "max_w": w.max()}
    row["ips_lo"], row["ips_hi"], _ = ips_ci(w, r)
    row["snips_lo"], row["snips_hi"], _ = snips_ci(w, r)
    for m in caps:
        wc = clip(w, m)
        row[f"ipsclip_{m}"] = ips(wc, r)
        lo, hi, _ = ips_ci(wc, r)
        row[f"ipsclip_{m}_lo"], row[f"ipsclip_{m}_hi"] = lo, hi
    return row


def metrics(est, truth, lo=None, hi=None):
    est = np.asarray(est)
    out = {"bias": est.mean() - truth, "sd": est.std(ddof=1), "rmse": math.sqrt(np.mean((est - truth) ** 2))}
    if lo is not None:
        out["coverage"] = float(np.mean((np.asarray(lo) <= truth) & (truth <= np.asarray(hi))))
    return out


def main():
    OUT.mkdir(exist_ok=True)
    dev_rows, test_rows, chosen = [], [], {}
    for eps in EPS:
        b = Bandit(eps=eps)
        truth = b.true_value("target")
        logging_value = b.true_value("logging")
        dev = pd.DataFrame([one_run(b, s, CAPS) for s in DEV_SEEDS])
        rmse = {m: metrics(dev[f"ipsclip_{m}"], truth)["rmse"] for m in CAPS}
        best = min(rmse, key=rmse.get)
        chosen[eps] = best
        for m in CAPS:
            dev_rows.append({"eps": eps, "cap": m, **metrics(dev[f"ipsclip_{m}"], truth)})

        test = pd.DataFrame([one_run(b, s, [best]) for s in TEST_SEEDS])
        base = {"eps": eps, "true_target_value": truth, "true_logging_value": logging_value,
                "mean_ess": test["ess"].mean(), "mean_max_weight": test["max_w"].mean(), "chosen_cap": best}
        test_rows.append({**base, "estimator": "naive", **metrics(test["naive"], truth)})
        test_rows.append({**base, "estimator": "ips", **metrics(test["ips"], truth, test["ips_lo"], test["ips_hi"])})
        test_rows.append({**base, "estimator": "snips", **metrics(test["snips"], truth, test["snips_lo"], test["snips_hi"])})
        test_rows.append({**base, "estimator": f"ips_clip", **metrics(test[f"ipsclip_{best}"], truth,
                                                                       test[f"ipsclip_{best}_lo"], test[f"ipsclip_{best}_hi"])})
        print(f"eps={eps}: truth {truth:.4f}, ESS {test['ess'].mean():.0f}/{N_ROUNDS}, cap chosen on dev: {best}")

    dev_df = pd.DataFrame(dev_rows)
    test_df = pd.DataFrame(test_rows)
    dev_df.to_csv(OUT / "sim_clipping_dev.csv", index=False, float_format="%.5f")
    test_df.to_csv(OUT / "sim_test.csv", index=False, float_format="%.5f")
    print(test_df[["eps", "estimator", "bias", "sd", "rmse", "coverage", "mean_ess", "chosen_cap"]].to_string(index=False))


if __name__ == "__main__":
    main()

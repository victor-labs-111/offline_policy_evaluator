import numpy as np

from opeval.estimators import ess, ips, ips_ci, naive, snips, snips_ci
from opeval.simulate import Bandit

for eps in [1.0, 0.3, 0.1, 0.03]:
    b = Bandit(eps=eps)
    truth = b.true_value()
    rng = np.random.default_rng(1)
    res = []
    for _ in range(200):
        d = b.log(5000, rng)
        w = d["q"] / d["p"]
        lo, hi, _ = ips_ci(w, d["reward"])
        slo, shi, _ = snips_ci(w, d["reward"])
        res.append((naive(d["reward"]), ips(w, d["reward"]), snips(w, d["reward"]), ess(w),
                    lo <= truth <= hi, slo <= truth <= shi))
    res = np.array(res)
    print(f"eps={eps} truth {truth:.4f} | naive {res[:, 0].mean():.4f} ips {res[:, 1].mean():.4f}+-{res[:, 1].std():.4f}"
          f" snips {res[:, 2].mean():.4f}+-{res[:, 2].std():.4f} ess {res[:, 3].mean():.0f}"
          f" coverage ips {res[:, 4].mean():.3f} snips {res[:, 5].mean():.3f}")

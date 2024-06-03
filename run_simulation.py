import numpy as np

from opeval.estimators import ess, ips, naive, snips
from opeval.simulate import Bandit

for eps in [1.0, 0.2, 0.05, 0.01]:
    b = Bandit(eps=eps)
    truth = b.true_value()
    rng = np.random.default_rng(1)
    res = []
    for _ in range(200):
        d = b.log(5000, rng)
        w = d["q"] / d["p"]
        res.append((naive(d["reward"]), ips(w, d["reward"]), snips(w, d["reward"]), ess(w)))
    res = np.array(res)
    print(f"eps={eps} truth {truth:.4f} | naive {res[:, 0].mean():.4f} ips {res[:, 1].mean():.4f}+-{res[:, 1].std():.4f}"
          f" snips {res[:, 2].mean():.4f}+-{res[:, 2].std():.4f} ess {res[:, 3].mean():.0f}")

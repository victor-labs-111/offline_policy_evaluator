"""two directions on the men campaign, compared with what the target policy actually got
A: random logs -> bts      B: bts logs -> uniform random"""
from opeval.estimators import importance_weights, summary
from opeval.obd import N_ITEMS, load, setup_a, setup_b

random, bts = load("random"), load("bts")
for name, df, truth in [("A random->bts", setup_a(random, bts, N_ITEMS["men"]), bts),
                        ("B bts->random", setup_b(bts, N_ITEMS["men"]), random)]:
    w = importance_weights(df["q"].values, df["p"].values)
    s = summary(w, df["click"].values)
    print(name, {k: s[k] for k in ["n", "ess", "max_weight", "mean_weight", "ips", "ips_ci", "snips", "snips_ci"]},
          "truth", truth["click"].mean())

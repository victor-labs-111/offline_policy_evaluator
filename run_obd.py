"""Off-policy evaluation on the Open Bandit Dataset (men campaign), compared with
the click rate each policy actually got in the same days and positions.

    python run_obd.py

Development days 2019-11-24..26, evaluation days 2019-11-27..30. The clipping
cap is chosen on development days (closest clipped-IPS estimate to the
on-policy click rate there, pooled over positions) and then used unchanged on
evaluation days. Reward unit: clicks per impression at one position (CTR).
Writes results/obd_*.csv/json/png.
"""
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from opeval.estimators import Z, clip, importance_weights, summary  # noqa: E402
from opeval.obd import CAMPAIGN, N_ITEMS, load, on_policy, setup_a, setup_b, support_report  # noqa: E402

DEV_DAYS = ["2019-11-24", "2019-11-25", "2019-11-26"]
EVAL_DAYS = ["2019-11-27", "2019-11-28", "2019-11-29", "2019-11-30"]
CAPS = [math.inf, 10000, 3000, 1000, 300, 100, 30, 10]
OUT = Path("results")


def truth(df):
    """on-policy CTR pooled over positions with a Wald CI"""
    p, n = df["click"].mean(), len(df)
    se = math.sqrt(p * (1 - p) / n)
    return {"ctr": p, "n": n, "clicks": int(df["click"].sum()), "lo": p - Z * se, "hi": p + Z * se}


def estimate(df, cap=math.inf):
    w = clip(importance_weights(df["q"].values, df["p"].values), cap)
    return summary(w, df["click"].values)


def pick_cap(dev, dev_truth):
    rows = []
    for c in CAPS:
        s = estimate(dev, c)
        rows.append({"cap": c, "ips": s["ips"], "snips": s["snips"], "ess": s["ess"],
                     "abs_err_ips": abs(s["ips"] - dev_truth)})
    tab = pd.DataFrame(rows)
    return tab.loc[tab["abs_err_ips"].idxmin(), "cap"], tab


def report(name, df, truth_df, cap):
    rows = []
    for period, days in [("eval", EVAL_DAYS), ("all", DEV_DAYS + EVAL_DAYS)]:
        for pos in ["pooled", 1, 2, 3]:
            sel = df["day"].isin(days) & ((df["position"] == pos) if pos != "pooled" else True)
            tsel = truth_df["day"].isin(days) & ((truth_df["position"] == pos) if pos != "pooled" else True)
            t = truth(truth_df[tsel])
            for label, c in [("no clip", math.inf), (f"clip {cap:g}", cap)]:
                if label != "no clip" and math.isinf(cap):
                    continue
                s = estimate(df[sel], c)
                rows.append({"setup": name, "period": period, "position": pos, "weights": label, "n_log": s["n"],
                             "ess": s["ess"], "max_weight": s["max_weight"], "naive": s["naive"],
                             "ips": s["ips"], "ips_lo": s["ips_ci"][0], "ips_hi": s["ips_ci"][1],
                             "snips": s["snips"], "snips_lo": s["snips_ci"][0], "snips_hi": s["snips_ci"][1],
                             "on_policy_ctr": t["ctr"], "on_policy_lo": t["lo"], "on_policy_hi": t["hi"],
                             "on_policy_n": t["n"], "rel_err_ips": s["ips"] / t["ctr"] - 1,
                             "rel_err_snips": s["snips"] / t["ctr"] - 1, "flags": ";".join(s["flags"])})
    return rows


def main():
    OUT.mkdir(exist_ok=True)
    n_items = N_ITEMS[CAMPAIGN]
    random, bts = load("random"), load("bts")
    meta = {"campaign": CAMPAIGN, "n_items": n_items, "rows_random": len(random), "rows_bts": len(bts),
            "clicks_random": int(random["click"].sum()), "clicks_bts": int(bts["click"].sum()),
            "days": sorted(random["day"].unique()), "dev_days": DEV_DAYS, "eval_days": EVAL_DAYS,
            "random_logging_prob_unique": sorted(random["propensity_score"].round(10).unique().tolist())}

    a = setup_a(random, bts, n_items)  # random logs -> BTS
    b = setup_b(bts, n_items)  # BTS logs -> random

    caps, rows = {}, []
    for name, df, truth_df in [("A_random_logs_to_bts", a, bts), ("B_bts_logs_to_random", b, random)]:
        dev, dev_truth = df[df["day"].isin(DEV_DAYS)], truth(truth_df[truth_df["day"].isin(DEV_DAYS)])["ctr"]
        cap, tab = pick_cap(dev, dev_truth)
        caps[name] = cap
        tab.to_csv(OUT / f"obd_clipping_dev_{name[0]}.csv", index=False, float_format="%.6g")
        rows += report(name, df, truth_df, cap)
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "obd_results.csv", index=False, float_format="%.6g")

    sup = support_report(bts, n_items)
    sup.to_csv(OUT / "obd_support_b.csv", index=False)
    meta["caps_chosen_on_dev"] = {k: (None if math.isinf(v) else v) for k, v in caps.items()}
    meta["b_target_mass_without_support_max"] = float(sup["target_mass_without_support"].max())
    meta["a_target_zero_prob_rows"] = int((a["q"] == 0).sum())
    (OUT / "obd_meta.json").write_text(json.dumps(meta, indent=2))

    # clipping sensitivity on the evaluation days (descriptive, cap was already fixed on dev)
    sens = []
    for name, df, truth_df in [("A_random_logs_to_bts", a, bts), ("B_bts_logs_to_random", b, random)]:
        ev = df[df["day"].isin(EVAL_DAYS)]
        t = truth(truth_df[truth_df["day"].isin(EVAL_DAYS)])["ctr"]
        for c in CAPS:
            s = estimate(ev, c)
            sens.append({"setup": name, "cap": c, "ips": s["ips"], "ips_lo": s["ips_ci"][0], "ips_hi": s["ips_ci"][1],
                         "snips": s["snips"], "ess": s["ess"], "truth": t})
    sens = pd.DataFrame(sens)
    sens.to_csv(OUT / "obd_clipping_eval.csv", index=False, float_format="%.6g")

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for i, (name, g) in enumerate(sens.groupby("setup")):
        x = [1e5 if math.isinf(c) else c for c in g["cap"]]
        ax[i].plot(x, g["ips"], "o-", label="clipped IPS")
        ax[i].fill_between(x, g["ips_lo"], g["ips_hi"], alpha=0.2)
        ax[i].plot(x, g["snips"], "s--", label="clipped SNIPS")
        ax[i].axhline(g["truth"].iloc[0], color="k", lw=1, label="on-policy CTR")
        ax[i].axvline(1e5 if math.isinf(caps[name]) else caps[name], color="grey", ls=":", label="cap from dev days")
        ax[i].set_xscale("log")
        ax[i].set_title(name.replace("_", " "))
        ax[i].set_xlabel("cap M (10^5 = none)")
        ax[i].set_ylabel("CTR, evaluation days")
        ax[i].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "obd_clipping.png", dpi=120)

    show = res[(res["period"] == "eval") & (res["position"] == "pooled")]
    print(json.dumps(meta, indent=1, default=str)[:900])
    print(show[["setup", "weights", "n_log", "ess", "max_weight", "naive", "ips", "ips_lo", "ips_hi", "snips",
                "on_policy_ctr", "on_policy_lo", "on_policy_hi", "rel_err_ips", "rel_err_snips"]].to_string(index=False))


if __name__ == "__main__":
    main()

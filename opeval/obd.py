"""Open Bandit Dataset (full size v1.0, 2020-08-18): loading and the two
evaluation set-ups used in run_obd.py. Campaign "men" only (34 items, 3 positions,
2019-11-24 .. 2019-11-30, both logging policies running at the same time).

Positions are evaluated separately (position = part of the context, as in obp):
each impression row is one decision "which item at this position".

A  random logs -> estimate BTS          (good overlap, uniform logging p = 1/34)
   target pi(item | day, position) = share of BTS impressions that day at that
   position showing the item (from ~4M BTS rows, so ~known).
   truth = BTS click rate in the BTS logs, same day and position.
B  BTS logs -> estimate uniform random  (poor overlap)
   w = (1/34) / logged propensity_score, exact (the score is the live policy's)
   truth = click rate in the random logs, same day and position.

Note: obp's BernoulliTS(is_zozotown_prior=True) is a fixed policy and does not
reproduce the logged, time-varying BTS propensities (see README), so it is not
used as the target for A.
"""
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path("data/open_bandit_dataset")
CAMPAIGN = "men"
N_ITEMS = {"men": 34, "women": 46, "all": 80}
COLS = ["timestamp", "item_id", "position", "click", "propensity_score"]


def load(policy, campaign=CAMPAIGN, data_dir=DATA_DIR):
    path = Path(data_dir) / policy / campaign / f"{campaign}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing, see data/README.md")
    df = pd.read_csv(path, usecols=COLS)
    ts = pd.to_datetime(df["timestamp"], utc=True)
    df["day"] = ts.dt.strftime("%Y-%m-%d")
    df = df.drop(columns="timestamp")
    df["policy"] = policy
    if df["propensity_score"].le(0).any():
        raise ValueError(f"{policy}: logged propensity <= 0")
    return df


def daily_action_shares(bts, n_items):
    """pi(item | day, position) from BTS impressions, shape preserved as a frame
    with columns day, position, item_id, share (all items, zeros filled)"""
    counts = bts.groupby(["day", "position", "item_id"]).size()
    full = pd.MultiIndex.from_product([sorted(bts["day"].unique()), sorted(bts["position"].unique()),
                                       range(n_items)], names=["day", "position", "item_id"])
    counts = counts.reindex(full, fill_value=0)
    shares = counts / counts.groupby(level=["day", "position"]).transform("sum")
    return shares.rename("share").reset_index()


def setup_a(random, bts, n_items):
    """rows of the random log with target prob (BTS daily share) and logging prob"""
    shares = daily_action_shares(bts, n_items)
    df = random.merge(shares, on=["day", "position", "item_id"], how="left", validate="many_to_one")
    df["q"] = df["share"].fillna(0.0)
    df["p"] = df["propensity_score"]
    return df


def setup_b(bts, n_items):
    df = bts.copy()
    df["q"] = 1.0 / n_items
    df["p"] = df["propensity_score"]
    return df


def on_policy(df):
    """click rate per (day, position) of the policy that logged df"""
    return df.groupby(["day", "position"])["click"].agg(["mean", "size", "sum"]).reset_index()


def support_report(bts, n_items):
    """(day, position, item) cells that BTS never showed. The uniform target puts
    1/n_items on each of them; that mass is invisible to IPS in set-up B."""
    seen = bts.groupby(["day", "position"])["item_id"].nunique()
    missing = n_items - seen
    return pd.DataFrame({"items_never_shown": missing, "target_mass_without_support": missing / n_items}).reset_index()

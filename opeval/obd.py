"""open bandit dataset, men campaign (34 items, 3 positions, 2019-11-24..30)"""
from pathlib import Path

import pandas as pd

DATA_DIR = Path("data/open_bandit_dataset")
COLS = ["timestamp", "item_id", "position", "click", "propensity_score"]


def load(policy, campaign="men"):
    df = pd.read_csv(DATA_DIR / policy / campaign / f"{campaign}.csv", usecols=COLS)
    df["day"] = pd.to_datetime(df["timestamp"], utc=True).dt.strftime("%Y-%m-%d")
    return df.drop(columns="timestamp")

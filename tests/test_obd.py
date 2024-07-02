import numpy as np
import pandas as pd
import pytest

from opeval.estimators import importance_weights, ips, snips
from opeval.obd import daily_action_shares, on_policy, setup_a, setup_b, support_report


@pytest.fixture
def toy():
    bts = pd.DataFrame({"day": ["d1"] * 4 + ["d2"] * 2, "position": [1, 1, 1, 2, 1, 1],
                        "item_id": [0, 0, 1, 2, 2, 2], "click": [1, 0, 0, 1, 0, 1],
                        "propensity_score": [0.5, 0.5, 0.25, 0.9, 0.8, 0.8]})
    rnd = pd.DataFrame({"day": ["d1", "d1", "d2"], "position": [1, 2, 1], "item_id": [0, 1, 2],
                        "click": [1, 0, 1], "propensity_score": [1 / 3] * 3})
    return rnd, bts


def test_daily_shares(toy):
    _, bts = toy
    s = daily_action_shares(bts, 3).set_index(["day", "position", "item_id"])["share"]
    assert s[("d1", 1, 0)] == pytest.approx(2 / 3) and s[("d1", 1, 1)] == pytest.approx(1 / 3)
    assert s[("d1", 1, 2)] == 0 and s[("d2", 1, 2)] == 1
    assert s.groupby(level=["day", "position"]).sum().dropna().le(1 + 1e-12).all()


def test_setup_a_weights(toy):
    rnd, bts = toy
    a = setup_a(rnd, bts, 3)
    # d1 pos1: BTS showed item 0 in 2 of 3 impressions; d1 pos2: BTS only showed item 2, so the
    # target never plays item 1 there (weight 0); d2 pos1: only item 2
    assert list(a["q"].round(6)) == [round(2 / 3, 6), 0.0, 1.0]
    w = importance_weights(a["q"], a["p"])
    assert list(w.round(6)) == [2.0, 0.0, 3.0]


def test_setup_b_and_support(toy):
    _, bts = toy
    b = setup_b(bts, 3)
    assert (b["q"] == 1 / 3).all() and (b["p"] == bts["propensity_score"]).all()
    sup = support_report(bts, 3).set_index(["day", "position"])
    assert sup.loc[("d1", 1), "items_never_shown"] == 1  # item 2 never shown at d1 pos1
    assert sup.loc[("d1", 1), "target_mass_without_support"] == pytest.approx(1 / 3)


def test_on_policy(toy):
    _, bts = toy
    t = on_policy(bts).set_index(["day", "position"])
    assert t.loc[("d1", 1), "mean"] == pytest.approx(1 / 3)


def test_matches_obp_on_bundled_sample():
    """our IPS / SNIPS == obp's IPW / SNIPW on the small OBD sample shipped with obp"""
    from obp.dataset import OpenBanditDataset
    from obp.ope import InverseProbabilityWeighting, SelfNormalizedInverseProbabilityWeighting
    from obp.policy import BernoulliTS

    ds = OpenBanditDataset(behavior_policy="random", campaign="men")
    fb = ds.obtain_batch_bandit_feedback()
    pol = BernoulliTS(n_actions=ds.n_actions, len_list=ds.len_list, is_zozotown_prior=True, campaign="men",
                      random_state=12345)
    ad = pol.compute_batch_action_dist(n_rounds=fb["n_rounds"], n_sim=20000)
    q = ad[np.arange(fb["n_rounds"]), fb["action"], fb["position"]]
    w = importance_weights(q, fb["pscore"])
    kw = dict(reward=fb["reward"], action=fb["action"], position=fb["position"], pscore=fb["pscore"], action_dist=ad)
    assert ips(w, fb["reward"]) == pytest.approx(InverseProbabilityWeighting().estimate_policy_value(**kw))
    assert snips(w, fb["reward"]) == pytest.approx(
        SelfNormalizedInverseProbabilityWeighting().estimate_policy_value(**kw))

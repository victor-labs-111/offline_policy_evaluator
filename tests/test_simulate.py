import numpy as np
import pytest

from opeval.estimators import importance_weights, ips, snips
from opeval.simulate import Bandit


def test_distributions_sum_to_one():
    b = Bandit(eps=0.1)
    x = b.contexts(100, np.random.default_rng(0))
    np.testing.assert_allclose(b.logging_dist(x).sum(axis=1), 1)
    np.testing.assert_allclose(b.target_dist(x).sum(axis=1), 1)
    assert (b.logging_dist(x) >= 0.1 / b.n_actions - 1e-12).all()  # eps floor -> full support


def test_uniform_logging():
    b = Bandit(eps=1.0)
    x = b.contexts(10, np.random.default_rng(0))
    np.testing.assert_allclose(b.logging_dist(x), 1 / b.n_actions)


def test_true_value_matches_on_policy_simulation():
    b = Bandit(eps=0.3)
    rng = np.random.default_rng(1)
    x = b.contexts(200_000, rng)
    pi = b.target_dist(x)
    a = (pi.cumsum(axis=1) < rng.random((len(x), 1))).sum(axis=1).clip(max=b.n_actions - 1)
    r = rng.random(len(x)) < b.click_prob(x)[np.arange(len(x)), a]
    assert r.mean() == pytest.approx(b.true_value("target"), abs=0.004)


def test_ips_unbiased_on_average():
    b = Bandit(eps=0.3)
    truth = b.true_value("target")
    rng = np.random.default_rng(2)
    est = []
    for _ in range(300):
        d = b.log(2000, rng)
        w = importance_weights(d["q"], d["p"])
        est.append((ips(w, d["reward"]), snips(w, d["reward"]), d["reward"].mean()))
    est = np.array(est)
    se = est[:, 0].std() / np.sqrt(len(est))
    assert abs(est[:, 0].mean() - truth) < 4 * se
    assert abs(est[:, 2].mean() - truth) > 0.05  # naive estimates the logging policy, not the target


def test_less_exploration_less_ess():
    from opeval.estimators import ess

    rng = np.random.default_rng(3)
    out = []
    for eps in [1.0, 0.1]:
        d = Bandit(eps=eps).log(5000, rng)
        out.append(ess(importance_weights(d["q"], d["p"])))
    assert out[0] > out[1]

import math

import numpy as np
import pytest

from opeval.estimators import (clip, ess, importance_weights, ips, ips_ci, naive, snips, snips_ci, summary,
                               support_gap)


def test_spec_example():
    w, r = np.array([2.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0])
    assert ips(w, r) == pytest.approx(2 / 3)
    assert snips(w, r) == pytest.approx(2 / 3)
    assert ess(w) == pytest.approx(9 / 5)


def test_spec_drop_zero_weight_row():
    w, r = np.array([2.0, 1.0]), np.array([1.0, 0.0])
    assert ips(w, r) == pytest.approx(1.0)  # IPS changes: denominator is the number of rows
    assert snips(w, r) == pytest.approx(2 / 3)  # SNIPS doesn't: zero weights add nothing to either sum


def test_all_zero_weights():
    w, r = np.zeros(3), np.array([1.0, 0.0, 1.0])
    assert ips(w, r) == 0.0
    assert math.isnan(snips(w, r))
    assert math.isnan(ess(w))
    s = summary(w, r)
    assert "all_zero_weights" in s["flags"] and math.isnan(s["snips"])


def test_logging_prob_zero_is_an_error():
    with pytest.raises(ValueError):
        importance_weights([0.5, 0.5], [0.5, 0.0])


def test_bad_probabilities():
    with pytest.raises(ValueError):
        importance_weights([1.5], [0.5])
    with pytest.raises(ValueError):
        importance_weights([0.5, 0.5], [0.5])


def test_absent_support():
    # 2 contexts, 3 actions; logging never plays action 2 in context 0
    logging = np.array([[0.5, 0.5, 0.0], [0.2, 0.3, 0.5]])
    target = np.array([[0.0, 0.2, 0.8], [1.0, 0.0, 0.0]])
    assert support_gap(target, logging) == pytest.approx(0.4)  # (0.8 + 0) / 2
    assert support_gap(logging, logging) == 0.0


def test_absent_support_biases_ips():
    # target always plays action 1 (reward 1), logging never does -> IPS sees nothing
    w = importance_weights(np.zeros(4), np.full(4, 0.5))  # target prob of the LOGGED action (0) is 0
    assert ips(w, np.ones(4)) == 0.0  # true target value is 1: the gap is invisible in the log


def test_snips_scale_invariant():
    w, r = np.array([0.5, 2.0, 3.0]), np.array([1.0, 0.0, 1.0])
    assert snips(w, r) == pytest.approx(snips(10 * w, r))
    assert ips(10 * w, r) == pytest.approx(10 * ips(w, r))


def test_on_policy_weights_reduce_to_naive():
    r = np.array([1.0, 0.0, 0.0, 1.0])
    w = np.ones(4)
    assert ips(w, r) == snips(w, r) == naive(r) == 0.5
    assert ess(w) == pytest.approx(4)


def test_clip():
    assert list(clip([1, 5, 50], 10)) == [1, 5, 10]
    assert list(clip([1, 5, 50], math.inf)) == [1, 5, 50]


def test_cis_contain_point_estimate():
    rng = np.random.default_rng(0)
    w = rng.exponential(size=500)
    r = (rng.random(500) < 0.3).astype(float)
    lo, hi, se = ips_ci(w, r)
    assert lo < ips(w, r) < hi and se > 0
    lo, hi, se = snips_ci(w, r)
    assert lo < snips(w, r) < hi

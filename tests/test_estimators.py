import numpy as np
import pytest

from opeval.estimators import ess, ips, snips


def test_spec_example():
    w, r = np.array([2.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0])
    assert ips(w, r) == pytest.approx(2 / 3)
    assert snips(w, r) == pytest.approx(2 / 3)
    assert ess(w) == pytest.approx(9 / 5)


def test_spec_drop_zero_weight_row():
    w, r = np.array([2.0, 1.0]), np.array([1.0, 0.0])
    assert ips(w, r) == pytest.approx(1.0)
    assert snips(w, r) == pytest.approx(2 / 3)

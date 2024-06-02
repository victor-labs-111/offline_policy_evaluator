"""synthetic contextual bandit with known values

x ~ N(0, I), q(x,a) = sigmoid(theta_a . x + b_a)
logging  = (1 - eps) * softmax(beta0 * q) + eps / K
target   = softmax(beta1 * q)
"""
from dataclasses import dataclass

import numpy as np


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


@dataclass
class Bandit:
    n_actions: int = 10
    dim: int = 5
    base_rate: float = -2.5
    beta_logging: float = 5.0
    beta_target: float = 40.0
    eps: float = 0.2
    seed: int = 0

    def __post_init__(self):
        rng = np.random.default_rng(self.seed)
        self.theta = rng.normal(0, 0.6, size=(self.n_actions, self.dim))
        self.bias = self.base_rate + rng.normal(0, 0.5, size=self.n_actions)

    def click_prob(self, x):
        return 1 / (1 + np.exp(-(x @ self.theta.T + self.bias)))

    def logging_dist(self, x):
        return (1 - self.eps) * softmax(self.beta_logging * self.click_prob(x)) + self.eps / self.n_actions

    def target_dist(self, x):
        return softmax(self.beta_target * self.click_prob(x))

    def true_value(self, policy="target", n=1_000_000, seed=10_000):
        x = np.random.default_rng(seed).normal(size=(n, self.dim))
        dist = self.target_dist(x) if policy == "target" else self.logging_dist(x)
        return float(np.mean(np.sum(dist * self.click_prob(x), axis=1)))

    def log(self, n, rng):
        x = rng.normal(size=(n, self.dim))
        p0 = self.logging_dist(x)
        a = np.minimum((p0.cumsum(axis=1) < rng.random((n, 1))).sum(axis=1), self.n_actions - 1)
        idx = np.arange(n)
        r = (rng.random(n) < self.click_prob(x)[idx, a]).astype(float)
        return {"action": a, "reward": r, "p": p0[idx, a], "q": self.target_dist(x)[idx, a]}

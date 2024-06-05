"""Synthetic contextual bandit with known policy values.

    x ~ N(0, I_d)
    q(x, a) = P(click | x, a) = sigmoid(theta_a . x + b_a)        (true reward model)
    logging  pi_0(a|x) = (1 - eps) * softmax(beta0 * s(x, .)) + eps / K
             s = click model with perturbed coefficients (an older, worse model
             the logging system trusts too much)
    target   pi(a|x)   = softmax(beta1 * q(x, .))                  (uses the true q)

`eps` is the exploration knob: small eps -> logging rarely tries what the
target likes -> big weights, low ESS. eps = 1 is uniform logging.

True value of a policy = E_x sum_a pi(a|x) q(x,a), computed by averaging the
exact inner sum over many fresh contexts (no reward sampling noise).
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
    base_rate: float = -2.5  # ~8% average click rate
    beta_logging: float = 50.0
    beta_target: float = 50.0
    logging_noise: float = 0.6  # how wrong the logging system's click model is
    eps: float = 0.2
    seed: int = 0

    def __post_init__(self):
        rng = np.random.default_rng(self.seed)
        self.theta = rng.normal(0, 0.6, size=(self.n_actions, self.dim))
        self.bias = self.base_rate + rng.normal(0, 0.5, size=self.n_actions)
        self.theta_logging = self.theta + rng.normal(0, self.logging_noise, size=self.theta.shape)

    def click_prob(self, x):
        return 1 / (1 + np.exp(-(x @ self.theta.T + self.bias)))

    def logging_score(self, x):
        return 1 / (1 + np.exp(-(x @ self.theta_logging.T + self.bias)))

    def logging_dist(self, x):
        k = self.n_actions
        return (1 - self.eps) * softmax(self.beta_logging * self.logging_score(x)) + self.eps / k

    def target_dist(self, x):
        return softmax(self.beta_target * self.click_prob(x))

    def contexts(self, n, rng):
        return rng.normal(size=(n, self.dim))

    def true_value(self, policy="target", n=1_000_000, seed=10_000):
        x = self.contexts(n, np.random.default_rng(seed))
        dist = self.target_dist(x) if policy == "target" else self.logging_dist(x)
        return float(np.mean(np.sum(dist * self.click_prob(x), axis=1)))

    def log(self, n, rng):
        """one logged dataset: returns dict with x, action, reward, logging p, target q"""
        x = self.contexts(n, rng)
        p0 = self.logging_dist(x)
        # inverse-cdf sampling of one action per row
        u = rng.random((n, 1))
        a = (p0.cumsum(axis=1) < u).sum(axis=1)
        a = np.minimum(a, self.n_actions - 1)
        idx = np.arange(n)
        r = (rng.random(n) < self.click_prob(x)[idx, a]).astype(float)
        return {"x": x, "action": a, "reward": r, "p": p0[idx, a], "q": self.target_dist(x)[idx, a],
                "logging_dist": p0, "target_dist": self.target_dist(x)}

"""estimate BTS's click rate from the random logs, compare with what BTS actually got"""
import numpy as np
from obp.policy import BernoulliTS

from opeval.estimators import importance_weights, ips, ips_ci, snips
from opeval.obd import load

random, bts = load("random"), load("bts")

# target: obp's BernoulliTS with the zozotown prior = the bts that was running (?)
pol = BernoulliTS(n_actions=34, len_list=3, is_zozotown_prior=True, campaign="men", random_state=12345)
dist = pol.compute_batch_action_dist(n_rounds=1, n_sim=100000)[0]  # same for every round, (34, 3)
q = dist[random["item_id"].values, random["position"].values - 1]
w = importance_weights(q, random["propensity_score"].values)
r = random["click"].values

print("ips", ips(w, r), ips_ci(w, r)[:2], "snips", snips(w, r))
print("bts on-policy ctr", bts["click"].mean())

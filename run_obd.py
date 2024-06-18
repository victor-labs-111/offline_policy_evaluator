"""estimate BTS's click rate from the random logs, compare with what BTS actually got
(same days, same positions)"""
from opeval.estimators import importance_weights, ips, ips_ci, snips
from opeval.obd import N_ITEMS, load, setup_a

random, bts = load("random"), load("bts")

# obp's BernoulliTS(is_zozotown_prior=True) is NOT the policy that logged bts/:
# the logged propensities change all the time (hundreds of distinct values per
# item/position) and only correlate 0.73 with the prior policy. use what bts
# actually did: its daily share of each item at each position
a = setup_a(random, bts, N_ITEMS["men"])
w = importance_weights(a["q"].values, a["p"].values)
r = a["click"].values
print("ips", ips(w, r), ips_ci(w, r)[:2], "snips", snips(w, r))
print("bts on-policy ctr", bts["click"].mean())

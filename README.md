# ope-bandits

How far can you trust an estimate of a new policy's click rate computed only
from logs collected by a different policy? Naive vs IPS vs self-normalised IPS
(SNIPS), clipping, and effective sample size: first in a simulator where the
true value is known, then on the Open Bandit Dataset, where two policies ran
side by side so each one's real click rate is available as a check.

## Estimators (`opeval/estimators.py`)

For logged rounds with action a, reward r, logging prob p = π₀(a|x) and target
prob q = π(a|x):

| | formula |
| --- | --- |
| weight | w = q / p |
| naive | mean(r): the logging policy's own value |
| IPS | mean(w·r) |
| SNIPS | Σw·r / Σw |
| ESS | (Σw)² / Σw² |
| clipped | w → min(w, M) |

Edge cases are flagged, never turned into numbers:
- a logged action with p ≤ 0 raises;
- all-zero weights give IPS 0 and SNIPS/ESS `nan` with an `all_zero_weights` flag;
- missing support (the target puts mass where the logger never acts) is
  invisible in the logged rows, so `support_gap()` needs the full logging
  distribution.

CIs: normal for IPS (from the w·r terms), delta method for SNIPS.

Spec checks in `tests/test_estimators.py`: weights (2, 0, 1) and rewards
(1, 0, 0) give IPS = SNIPS = 2/3 and ESS = 9/5; dropping the zero-weight row
gives IPS = 1 and SNIPS = 2/3. The tests also cover absent support, all-zero
weights and p = 0. `tests/test_obd.py` checks that IPS/SNIPS here equal obp's
`InverseProbabilityWeighting` / `SelfNormalizedInverseProbabilityWeighting`
on obp's bundled sample.

## 1. Simulation (`run_simulation.py`)

Setup (`opeval/simulate.py`):
- 10 actions and 5-d Gaussian contexts; click probability = sigmoid(θₐ·x + bₐ),
  about 8% on average.
- The target picks greedily on the true click model.
- The logger picks greedily on a *wrong* click model (perturbed θ) and
  explores uniformly with probability ε.
- The true target value is 0.3274, computed exactly from the click model over
  10⁶ contexts. The logger's own value is 0.11-0.21.
- 5,000 logged rounds per run. The clipping cap is chosen per ε on 200
  development runs (lowest RMSE). Everything below comes from 1,000 separate
  test runs.

| ε (exploration) | mean ESS | naive bias | IPS RMSE | SNIPS RMSE | clipped IPS RMSE (cap) | IPS / SNIPS 95% coverage |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1.0 (uniform) | 639 | −0.216 | 0.023 | **0.019** | 0.023 (none) | 0.954 / 0.947 |
| 0.3 | 323 | −0.144 | 0.033 | **0.027** | 0.033 (none) | 0.957 / 0.952 |
| 0.1 | 121 | −0.123 | 0.057 | **0.045** | 0.057 (none) | 0.928 / 0.923 |
| 0.03 | 42 | −0.116 | 0.100 | **0.076** | 0.095 (300) | 0.867 / 0.879 |

![simulation](results/sim_rmse.png)

* **Naive is the wrong quantity.** It estimates the logger's click rate, off
  by 0.12-0.22 with tiny variance, so it looks very confident.
* **IPS and SNIPS are close to unbiased; SNIPS has 15-25% lower RMSE** at
  every overlap level.
* **Error grows as ESS shrinks.** RMSE roughly scales like 1/√ESS: from ESS 639
  to 42 (15×) it grows 4×. Nominal 95% intervals cover only ~87% at ESS ≈ 40,
  because a few huge weights dominate and the normal approximation breaks.
* **Clipping hardly helps here.** On development runs no clipping was best
  except at ε = 0.03 (cap 300, RMSE 0.100 → 0.095, with bias −0.011).
  Aggressive caps (≤ 20) cut variance but add more bias than they remove
  (right panel).

## 2. Open Bandit Dataset (`run_obd.py`)

**Data:** Open Bandit Dataset full size v1.0 (`VERSION`: 08/18/2020),
`open_bandit_dataset.zip` from https://research.zozo.com/data.html, sha256
`e8ec1819…` (see `data/README.md`). Licence: CC BY 4.0. Saito et al. 2020.

* **Campaign "men" only:** 34 items, 3 positions (left/center/right),
  2019-11-24 to 2019-11-30.
* **Two logging policies** ran in parallel (an A/B test):
  * uniform random: 452,949 impressions, 2,321 clicks, p = 1/34;
  * Bernoulli Thompson sampling (BTS): 4,077,727 impressions, 27,495 clicks,
    logged propensities 1e-6 to 0.73.
* **No sampling:** all rows of the campaign are used.
* **Reward unit:** clicks per impression at one position. Positions are
  evaluated separately and pooled by averaging over impressions.
* **Matching:** each estimate is compared with the other policy's real CTR on
  the **same days and positions**.
* **Time split:** development days 24–26 Nov (clipping cap chosen there),
  evaluation days 27–30 Nov.

Two directions:

* **A. random logs → estimate BTS** (good overlap, weights ≤ 14.3).
  - **The live BTS policy kept changing.** The BTS log has hundreds of distinct
    propensities per item and position.
  - **obp's fixed-prior BTS is a different policy.** `BernoulliTS(is_zozotown_prior=True)`
    correlates only 0.73 with the logged propensities (e.g. item 27, position 1:
    0.02 vs 0.27 logged), so it isn't used as the target.
  - **Target used:** BTS's *daily* share of each item at each position, from
    the BTS logs.
* **B. BTS logs → estimate uniform random** (poor overlap).
  - Weights are (1/34) / logged propensity, so they're exact, and reach 29,412.
  - Support is complete: BTS showed every item at every position every day
    (`results/obd_support_b.csv`).

**Evaluation days, positions pooled** (`results/obd_results.csv`):

| | rows | ESS | naive | IPS [95% CI] | SNIPS [95% CI] | real CTR [95% CI] |
| --- | ---: | ---: | ---: | --- | --- | --- |
| A random→BTS | 258,892 | 53,070 | 0.00506 | 0.00616 [0.00547, 0.00685] | 0.00623 [0.00554, 0.00693] | **0.00666** [0.00656, 0.00677] |
| B BTS→random | 2,321,668 | **585** | 0.00666 | 0.00523 [0.00491, 0.00556] | 0.00436 [0.00391, 0.00480] | **0.00506** [0.00479, 0.00533] |

* **A:** IPS is 7.5% low, but its interval contains the real CTR. Naive (the
  random policy's own CTR) is 24% low.
* **B:** 2.3M logged rows are worth an ESS of only 585; the top 0.1% of rows
  carry 20% of the total weight. IPS lands within 3.4% of the truth, while
  **SNIPS is 14% low and its interval misses the truth.** The mean weight is
  1.10 instead of ≈1, because a handful of rows with weights in the
  thousands inflate SNIPS's denominator, and none of those rows has a click.
  Over all 7 days (ESS 1,513), SNIPS is 7% low and IPS 2.5% high.

**Per position the picture is worse.** For A, IPS errors are −23% / +14% / −14%
at positions 1/2/3, and position 1's interval misses the real CTR. For B,
position 2 has ESS 111 and SNIPS is 44% low. Two assumptions are likely
behind this:
- **BTS changed within each day.** A uses daily shares, which ignores this.
- **The three positions are one recommendation.** Treating each position as an
  independent decision ignores interactions between the items shown together.

**Clipping** (`results/obd_clipping_*.csv`, `results/obd_clipping.png`): on the
development days no cap improved IPS. Ties were broken toward the least
clipping, so no cap was used on the evaluation days.

![clipping](results/obd_clipping.png)

* In B, clipped IPS doesn't move until M < 300. The rows with weights in the
  thousands have no clicks, so capping them changes nothing in Σw·r.
* SNIPS moves a lot with M, because clipping shrinks its denominator. From M ≈ 3,000
  to 300 it sits just above the truth (0.0051-0.0053 vs 0.00506). So SNIPS's
  apparent bias here comes from exactly those zero-click, extreme-weight rows.
* At M = 10, IPS drops to 0.0045 (12% low). That's the clipping bias
  showing up.

## Takeaways

1. With good overlap (A, uniform logging), plain IPS/SNIPS recover the other
   policy's CTR within the uncertainty when pooled. The per-position cells show
   the extra error from a target policy that's only approximately known.
2. With poor overlap (B), ESS, not the row count, determines what you know. 2.3M rows
   gave an ESS of 585. SNIPS, usually the safer choice (as in the simulation),
   was the worse estimator here because of a few zero-click extreme weights.
3. Clipping and self-normalisation are bias–variance knobs with data-specific
   behaviour. The cap has to be chosen on separate data, and its effect
   reported, not assumed.

## Running

```bash
python3.10 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # obp 0.5.7 pins torch 1.12, numpy 1.23.5, sklearn 1.1.3 ...
# full dataset: see data/README.md (only the men campaign is read)
python run_simulation.py                 # ~30 s
python run_obd.py                        # ~30 s
pytest
```

`requirements.txt` caps matplotlib at 3.8.4. obp 0.5.7 allows any matplotlib
3.x and seaborn 0.11.x, but seaborn 0.11.2 calls `matplotlib.cm.register_cmap`,
which matplotlib 3.9 removed, so `import obp` fails with 3.9.

## Caveats

* One campaign, one week, clicks only. 2,321 random-policy clicks limit A's
  precision.
* Positions are treated as independent decisions; the real system shows a
  3-item slate.
* The BTS target in A is a daily average of a policy that kept updating.
* Simulation conclusions depend on the simulator: one reward model, one kind of
  mismatch between logger and target, 5,000 rounds.
* Doubly robust estimation was not implemented.

## Layout

```
notes/      derivations.md (IPS expectation, support, SNIPS, clipping bias, ESS)
opeval/     estimators.py simulate.py obd.py
run_simulation.py  run_obd.py
notebooks/  01_obd_look.ipynb
results/    sim_*.csv/png, obd_*.csv/json/png
tests/
```

## References

* Saito, Aihara, Matsutani, Narita (2020). Open Bandit Dataset and Pipeline: Towards Realistic and Reproducible Off-Policy Evaluation. arXiv:2008.07146.
* Horvitz & Thompson (1952). A generalization of sampling without replacement from a finite universe. JASA.
* Swaminathan & Joachims (2015). The self-normalized estimator for counterfactual learning. NeurIPS.
* Ionides (2008). Truncated importance sampling. JCGS.
* Kish (1965). Survey Sampling (effective sample size).

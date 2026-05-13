# 12. Validation, Backtesting, and Closing the Loop

## The job you've been handed

RetailCo's pricing models have been live for 18 months. Three are in production: a base elasticity model on electronics, a CATE coupon-targeting model from Ch. 7, and a Thompson-sampling bandit on apparel markdowns from Ch. 8. The dashboards say green. Revenue is up. Nobody has retrained anything in nine months. The VP of Pricing asks, in a one-on-one you cannot dodge, "how do we know the models are still right?" You realise you do not have a good answer.

This is the operational chapter. It is about the practice of knowing whether your model is correct, catching it when it isn't, and treating the prices your team ships as an input to next quarter's data rather than as ground truth.

## Core idea: pricing has no clean test set

Validating a classifier is easy: the label exists, you held out 20%, you compute AUC.

Pricing has no label. Sales at the price you *didn't* set are *never* observed. Every validation you can run is an estimator of an unobservable counterfactual — you are, recursively, validating one estimator against another. There is no diagonal you can plot against truth, because truth never arrives. (Same simultaneity-and-counterfactual problem as Ch. 1, now wearing an operational hat.)

Two consequences most teams underweight. First, validation is itself a causal-inference problem with its own assumptions and failure modes. Second, no single check is sufficient — you need a portfolio of cheap, redundant checks. Good pricing teams run five mediocre validators on a schedule. Bad ones run one beautiful backtest, once, at launch.

And one thing the rest of the chapter keeps returning to: **production pricing is a data-generating process**. The prices the model sets today shape the data it sees tomorrow. Protect against that loop or the model will look fine, get worse, and continue to look fine.

## The validation portfolio

What follows is the working set, in roughly the order you should reach for them.

### 1. Held-out markets (the canonical backtest)

You met this in Ch. 6. The model runs on most geographies; a handful are held out and priced by the legacy rule. After $T$ weeks, compare outcomes in treated vs. held-out markets using the same synthetic-control or staggered-DiD machinery from Ch. 6.

What this *can* tell you: whether the deployed rule, in aggregate, beats the baseline.

What it *cannot* tell you: whether individual SKU predictions are right, whether elasticities are correctly *sized* (vs. just correctly *signed*), or whether a different model would have done better. The held-out test compares your model to your fallback, not to the truth.

Run it continuously, not just at launch. The modal failure at RetailCo's scale is "positive in launch quarter, never re-run."

### 2. A/A tests in production

If your "personalized pricing" model gives meaningfully different recommendations to two random halves of your user base, the model is overfit. This is the single most diagnostic check you can run on a CATE, and most CATE deployments fail it.

```python
# A/A on a deployed CATE: randomly split users into two halves
# of identical demographic composition. Score each half with the
# model. Compare the score distributions and the resulting
# pricing recommendations.

half_A, half_B = random_split(users, seed=...)
tau_A = model.predict(features(half_A))
tau_B = model.predict(features(half_B))

# Distribution shift in scores: should be ~zero.
ks_stat = ks_2samp(tau_A, tau_B).statistic

# Recommendation agreement: same bucket / same coupon decision
# for matched-on-features pairs across halves.
agreement = mean(bucket(tau_A_matched) == bucket(tau_B_matched))
```

A well-behaved CATE should give a KS statistic indistinguishable from a permutation null, and agreement should be near 100% when matched on the model's own features. Anything else means the model has learned noise that correlates with hash-bucket ID. Run monthly. Costs nothing. Has saved at least one personalization launch at every place I've watched one.

### 3. Calibration of elasticity predictions

Sign isn't enough. A magnitude-wrong elasticity will systematically over- or under-price.

Bucket SKU-week observations by predicted $\hat\varepsilon$ into deciles. Within each bucket, compute *realized* elasticity using whatever identification strategy is available — cleanest is a within-bucket IV from Ch. 4. Plot realized vs. predicted, expect the diagonal.

```python
# Calibration sketch
buckets = qcut(eps_hat, q=10)
calib = (
    df.groupby(buckets)
      .apply(lambda g: pd.Series({
          "eps_pred": g.eps_hat.mean(),
          "eps_real": iv_within(g),   # 2SLS on within-bucket data
          "n":        len(g),
      }))
)
plot(calib.eps_pred, calib.eps_real, "o")
plot([-5, 0], [-5, 0], "--")  # diagonal
```

Typical first-run pattern at RetailCo: a line of the right *slope* but offset toward zero — a regularization artefact, fixable with a one-parameter recalibration (isotonic or linear shrink). Wrong slope, or a scatter that doesn't track the diagonal, is a model-rebuild problem.

### 4. Online A/B tests of pricing *policy*

The gold standard. A/B-test the policy, not the model output. Two arms, two pricing rules (model vs. status-quo, or model A vs. model B), randomized at the unit that matches decision granularity — customer for offers, SKU-week for catalog repricing, geo for regional moves.

Powering is harder than it looks. Pricing effect sizes are typically 0.5–3% of revenue, variance is high, the cleanest randomization unit is often coarse. Run the power calculation honestly. If you need eight weeks at 60% of traffic to detect a 2% lift, that is the cost of knowing. Refusing to pay it is choosing to launch blind.

When the online result *disagrees* with your offline backtest, believe online but don't throw out the offline machinery. The gap is information — usually a regime difference, mis-specified synthetic control, survivorship in the SKU mix, or a promotion interaction not in the historical data. Investigate before you patch.

### 5. Holdouts when you can't true-holdout

Sometimes a clean A/B is impossible — regulation, contracts, B2B with too few accounts, an executive who won't withhold "the optimization." You still need *something*.

- **Shadow scoring.** Model runs on every transaction, generates $\hat p$, does not act. Log $\hat p$, observe actual $p$, compare implied vs. realized surplus. Catches catastrophic miscalibration without business risk.
- **Proxy outcomes.** Margin or contribution profit instead of conversion, when conversion signal is too noisy week-to-week.
- **Surrogate markets.** Hold out a structurally similar category or region and assume elasticity transfers. Always wrong; sometimes the only option.

Document the assumption you're buying. Shadow scoring assumes the model would have acted on the logged snapshot. Proxy outcomes assume the proxy moves with the true objective. Surrogate markets assume transferability. Mortgage payments, not gifts.

## Drift detection

Ch. 10 handled regime shifts as a modeling problem. Here we treat drift as a monitoring problem — what alarms do you wire up?

Three signals carry most of the weight.

**Rolling calibration.** The calibration plot above on a 4- or 8-week rolling window. Headline metric: calibration slope (regress $\varepsilon_\text{real}$ on $\hat\varepsilon$ across buckets; slope ~1, intercept ~0). Alert on slope outside [0.7, 1.3] for two consecutive windows.

**KS tests on input distributions.** Scoring-time vs. training-time feature distributions. Price-distribution shifts matter most — the model was trained on one $p$-distribution and is being asked to extrapolate. KS on $\log p$ above 0.15 is a yellow light.

```python
# Drift check, run nightly
from scipy.stats import ks_2samp

def drift_alarm(train_df, recent_df, cols, thresh=0.15):
    flags = {}
    for c in cols:
        ks = ks_2samp(train_df[c], recent_df[c]).statistic
        if ks > thresh:
            flags[c] = ks
    return flags
```

**Residual structure.** Residuals showing autocorrelation, trending mean, or category-specific bias that wasn't there at launch — something changed. A weekly residual plot looked at by a human beats most automated tests.

Why most teams don't have any of this: nobody gets promoted for building it, and it generates false alarms. The cost of not having it is a model silently regressing for months, by which point the cause is unrecoverable from the data.

## The data-generating process problem

The deepest issue, and the one most teams handle by ignoring it.

Production pricing changes what data you see. If your CATE always quotes high to "elastic" customers (large $|\tau(x)|$), you never observe what they'd have done at a low price. Next quarter's training data is generated under last quarter's policy. The elasticity at prices you *don't* charge becomes invisible.

In the limit, the model stops modeling the world and starts modeling its own past decisions. This is exploration starvation. It happens slowly. It looks fine on every check that doesn't explicitly probe the missing region of price space.

Two operational defenses:

1. **Reserve a probing budget.** A few percent of traffic, or a few SKU-weeks per category, priced under a deliberately random or counter-policy rule. Same exploration argument as Ch. 8 — UCB and Thompson Sampling bake it in; deterministic "ran a forest, shipped the argmax" pipelines don't.
2. **Audit the support of the deployed price distribution every quarter.** Where in $\log p$ space is the model actually deciding? If the distribution has collapsed onto a thin slice, you've stopped learning. Period.

Both cost short-term revenue. They are the insurance premium on continued learning. Skipping them is cheapest this month and most expensive next year.

## Backtesting structural models

BLP and other structural demand systems (→ Ch. 5) need their own treatment because the natural backtest — "predict next quarter's sales" — undersells what the model is for.

Three structural-specific tests:

- **Out-of-sample market prediction.** Estimate on markets $1..M-K$, predict equilibrium prices and shares for the held-out $K$ given characteristics and costs. Closest thing to a true test.
- **Leave-one-product-out.** Drop a product, refit, predict its share at observed prices. Failures usually mean product fixed effects are doing more work than the demand parameters.
- **Held-out years.** Refit on 2018–2022, predict 2023–2024. Clean failure on a held-out year usually tracks a regime shift (→ Ch. 10): locally fine, globally unstable.

None of these asks the question the model is *for*: counterfactual policy. You can't backtest "what would have happened under a merger / a tax / a new entrant" because that counterfactual didn't happen. Evaluate on the predictive sub-tasks; live with the uncertainty on the counterfactual.

## What goes wrong

Five failure modes, ranked by frequency.

1. **Overfit personalization that passes every check except A/A.** Fit on randomized coupons, clean DML nuisance, looks heterogeneous, recommends different prices to statistically identical customers. Nobody ran the A/A. Marketing reports the campaign "kind of worked," at an order of magnitude smaller than the offline forecast. Fix: A/A monthly, prune features that don't survive.
2. **Drift unnoticed because nobody owns the dashboard.** Calibration fine at launch, drifts over six months, alerts fire into a channel nobody watches, by month nine the slope is 0.5. Fix: route alerts to a person, not a channel.
3. **Exploration starvation.** Model converges, deployed-price distribution collapses, learning stops, model continues to look great on backward-looking metrics. Fix: probing budget, support audits.
4. **The dashboard says green.** Aggregate revenue up from a marketing push; pricing model is losing money in three categories; nobody decomposes. Fix: per-category calibration.
5. **"Validated at launch" means "validated forever."** Modal failure. Fix: scheduled re-validation as a calendar item.

## Worked example: RetailCo, six months in

The pricing team commissions a look-back on the CATE coupon-targeting model from Ch. 7. Live since week 1, ~200K targeted offers a week. Dashboard says green: redemption up 8%, attributed revenue ~$1.4M/quarter vs. blanket coupons.

Four checks.

**Held-out markets.** Two regions held out from the start. DiD on coupon-attributable revenue is +1.9% (95% CI [+0.4%, +3.4%]). Real, but smaller than the dashboard claim — most of the dashboard's "+8%" was self-selection.

**A/A.** Random-split, score both halves. KS on $\hat\tau$: 0.04 (permutation null mean 0.03). Bucket agreement: 96%. *Passes.* The heterogeneity surface is genuinely about customer features. (The surprise of the review; the team had been bracing for an A/A failure.)

**Calibration.** Bucket $\hat\tau$ into deciles, recover realized $\bar\tau$ using the original coupon-IV. Slope 0.62 (SE 0.08), intercept slightly negative. Ordering correct — top decile by predicted is top by realized — but biased low in magnitude by ~40%. A coupon predicted to lift conversion 5pp is actually lifting ~8pp.

**Drift.** Rolling KS on $\log p$: stable. Rolling KS on price-tier features: noticeable shift starting month 4, traced to a competitor-pricing change in two electronics subcategories. Calibration there has degraded; slope is 0.4.

Recommendations:

- Isotonic recalibration on the CATE outputs. Cheapest fix; recovers most of the 40% magnitude gap without retraining.
- Retrain the affected electronics subcategories on post-shift data, or carve them out under the legacy rule until the shift stabilizes.
- Wire A/A and calibration into a monthly job with a named on-call. Thresholds: A/A KS > 0.10, calibration slope outside [0.7, 1.3].
- Reserve 3% of coupon volume for randomized assignment to maintain exploration. Quarterly review.

The dashboard had been directionally true and quantitatively wrong, in two different ways at once. The fix took a week. Without the review, the model would have shipped under-sized coupons in a shifted competitive regime for another six months.

## Closing the loop

The rituals that distinguish good pricing teams from bad ones aren't technically sophisticated. They are calendar items.

- **Weekly elasticity check.** Someone, by name, looks at the rolling calibration plot and the residual plot for 20 minutes. Writes down whether anything moved.
- **Post-mortem on every major price change.** If price moved by more than X% on more than Y SKUs, write a short doc: predicted, actual, gap, why. File it. Re-read before the next major change.
- **Quarterly backtest rerun.** The held-out-markets test from launch, rerun — not redesigned. Did the gap narrow, widen, or hold?
- **Annual model audit.** Pull the model, refit on the latest year, compare parameters to deployed, decide whether to swap. Most years the answer is "no, deployed is still good." The point is asking.
- **If/then retraining triggers.** Calibration slope outside [0.7, 1.3] for two consecutive months: retrain. KS on a major input > 0.2: investigate, then retrain. Held-out-markets effect crosses zero: stop deployment, escalate.

This is operational discipline, not technical sophistication. The teams that win aren't doing more interesting econometrics than the ones that lose. They are running an unimpressive checklist on a schedule while the losing teams build the next model.

A pricing model is never finished. A pricing *program* is. The difference is the loop.

---

We started in Ch. 1 with the problem that makes pricing different — simultaneity, selection, equilibrium, an object whose true value the world will not return to you. Eleven chapters of method later, that hasn't changed. What has is that you now have machinery to *act* on partial knowledge, and a habit of *checking yourself* while you do. Closing the loop is the difference between an estimate and a price.

## Key references

- [Athey, S. & Imbens, G. (2017). The state of applied econometrics: causality and policy evaluation. JEP.](https://www.aeaweb.org/articles?id=10.1257/jep.31.2.3) — Good overview of held-out and synthetic-control style validation, framed for policy evaluation.
- [Chernozhukov, V. et al. (2018). Generic machine learning inference on heterogeneous treatment effects in randomized experiments.](https://arxiv.org/abs/1712.04802) — Methods for validating CATE estimators against randomized data, the formal version of the A/A and calibration checks.
- [Dimakopoulou, M., Athey, S., Imbens, G. (2017). Estimation considerations in contextual bandits.](https://arxiv.org/abs/1711.07077) — On exploration starvation and why deployed policies bias their own training data.
- [Gama, J. et al. (2014). A survey on concept drift adaptation. ACM CSUR.](https://dl.acm.org/doi/10.1145/2523813) — Drift detection from the ML monitoring side; most of what production pricing teams need is in here.
- [Athey, S., Bayati, M., Imbens, G., Qu, Z. (2019). Ensemble methods for causal effects in panel data settings. AEA P&P.](https://www.aeaweb.org/articles?id=10.1257/pandp.20191049) — Practical machinery for the panel-style backtest.

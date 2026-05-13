# 10. Structural Breaks, Regime Shifts, and Inflation

## The job you've been handed

It is April 2020. RetailCo's pricing models, trained carefully on 2018-2019 data with the BLP machinery from Chapter 5 (→ Ch. 5) and the cross-price corrections from Chapter 9 (→ Ch. 9), are issuing recommendations that border on insane. Pasta elasticity is reported at $-0.1$ — the model would happily double the price. Apparel elasticity is at $-4$ — the model wants to give it away. Both are wrong, in the sense that the firm that follows either recommendation will lose money. They are wrong in *opposite* directions on the same week, because pasta and apparel are no longer the same kinds of goods they were in 2019. The pricing team's question is: do we trust any of this?

The answer is no, and this chapter is about what to do instead. Elasticity is not a fundamental constant. It is the local slope of a demand function that depends on the macroeconomic environment, on reference prices, on category lifecycle, and on whatever else is in consumers' heads. When the regime shifts, that slope shifts with it. Using the 2019 elasticity for 2025 pricing is malpractice. Most pricing teams have no monitoring that would catch the drift.

## Core idea

The structural demand equation we've been using all along,

$$ \log q_t = \alpha + \varepsilon \log p_t + \beta' x_t + u_t, $$

silently assumed $\varepsilon$ was a fixed parameter. It isn't. Index it by time: $\varepsilon_t$. The interesting practitioner question is whether $\varepsilon_t$ moves slowly (drift) or jumps (a break), and whether you can tell the two apart while there's still time to do something about it.

Four channels move $\varepsilon_t$.

**Income effects.** The Marshallian elasticity from a regression conflates the substitution effect (Hicksian — relative-price response holding utility constant) with the income effect. When budgets tighten, the income effect grows; for normal goods this makes Marshallian demand *more* elastic, for inferior goods (store brands, value SKUs) *less* elastic. The Slutsky decomposition is the textbook version; what matters in practice is that the same SKU has a different elasticity depending on whether the household has slack.

**Reference price effects.** Consumers anchor on recently seen prices (Kahneman-Tversky, Mazumdar et al.). After a sustained price change the reference moves, and elasticity at the new price differs from elasticity at the old. Not a stationary parameter under sustained promotional pressure.

**Expectations.** When inflation is salient — when consumers are paying attention to prices for the first time in a decade — both elasticity and the propensity to switch brands rise. The 2021-2023 episode in the US, Europe, and the UK is the cleanest natural experiment in a generation.

**Category lifecycle.** New categories have inelastic early adopters and elastic mainstream buyers. The same Bluetooth speaker had $\varepsilon \approx -0.6$ in 2015 and $\varepsilon \approx -2.5$ in 2023. Neither is wrong; different points on the diffusion curve.

The mistake is treating $\varepsilon$ as something to be estimated once. Elasticity is a property of demand *in a given regime* — a stretch of time over which the channels above are roughly stable. Detection is half the job; modeling and acting is the other half.

## Detecting breaks

Three families of tests, in roughly increasing flexibility and decreasing interpretability.

**Chow (1960).** Known break date $T^*$ — say, the week of lockdowns. Fit on the full sample and the two sub-samples; F-test on residual sums of squares. Cheap and reasonable when the date is exogenously given. Its limit is that if you scan candidate dates and take the maximum F-statistic, the null is not $F$. Naive scanning is how an analyst finds "significant" breaks in data that has none.

**Quandt-Andrews.** The honest version: scan candidate dates in a middle window, take the supremum F, compare to its (wider) asymptotic distribution. Right test when you suspect *a* break but don't know when.

**Bai-Perron (1998, 2003).** Multiple unknown breaks. Right tool when the sample plausibly contains several regimes (pre-COVID, lockdown, reopening, inflation, post-inflation), with confidence intervals on dates and a selection criterion on the number of breaks. Slow on long panels, worth running annually as a diagnostic.

**Bayesian online change-point detection (Adams-MacKay 2007).** A sequential procedure maintaining a posterior over the run length since the last change point. Conceptually the right model for a live signal. In practice a simple rolling-window standard-error check catches the same breaks at one-tenth the implementation cost. We return to this in the worked example.

**Markov-switching (Hamilton 1989).** Different beast — posit $K$ unobserved regimes $s_t \in \{1, \ldots, K\}$ with Markov transitions, infer regime probabilities alongside regime-specific elasticities. Right tool when regimes *recur* rather than the world ratcheting permanently.

The diagnostic separating real breaks from noise is out-of-sample prediction error. Rolling forecasts of $\log q$ from a frozen model will spike in MAE when a regime shifts; if MAE is steady, the apparent coefficient drift is sampling noise.

## Time-varying coefficient models

Once you accept $\varepsilon$ moves, you have to model how. Three approaches, in order of how much you trust the data to tell you.

**Rolling-window OLS / IV.** The 80% solution. Fit the structural model on a sliding window (12, 26, or 52 weeks) and plot $\hat\varepsilon_t$. Honest about uncertainty, trivial to implement, falls out of any IV pipeline you already have. Window length is the bias-variance dial: shorter tracks regimes faster but noisier. A 26-week window with the Chapter 2 (→ Ch. 2) coupon instrument is a sensible default and the operational backbone of regime-aware pricing.

**State-space / Kalman filter.** Promote $\varepsilon_t$ to a latent state with random-walk evolution:

$$ \varepsilon_t = \varepsilon_{t-1} + \eta_t, \qquad \eta_t \sim \mathcal{N}(0, \sigma_\eta^2), $$

and observation $\log q_t = \alpha + \varepsilon_t \log p_t + \beta' x_t + u_t$. The Kalman filter delivers $\mathbb{E}[\varepsilon_t \mid \text{data up to } t]$ recursively. Strictly superior to rolling-window when $\sigma_\eta^2$ is well-chosen — the filter weights by recency smoothly where the window does abruptly. The cost: $\sigma_\eta^2$ controls how fast drift is allowed; mis-specify and you either miss the break or track noise. Estimate by marginal likelihood.

**Hierarchical Bayesian shrinkage over time and SKUs.** When (SKU, week) data is sparse, treat each SKU's elasticity path as a draw from a population distribution, shrinking each SKU toward the cross-sectional mean *and* each week toward its temporal neighbours (the Ch. 9 hierarchy with a time dimension added). The right model for RetailCo's long tail.

**Park-style varying-coefficient regression.** Time-varying coefficients via local linear smoothing (Hastie-Tibshirani 1993). Right framework when elasticity drifts smoothly with lifecycle. Less natural than state-space when regimes jump.

```python
# Rolling 26-week elasticity, with a coupon instrument
import numpy as np, pandas as pd
from linearmodels.iv import IV2SLS

def rolling_elasticity(panel, window=26):
    out = []
    for t in range(window, len(panel)):
        sub = panel.iloc[t-window:t]
        mod = IV2SLS.from_formula(
            "log_q ~ 1 + log_p + [log_p ~ coupon_z] + C(week_of_year)",
            data=sub
        ).fit(cov_type="robust")
        out.append({
            "t": panel.index[t],
            "eps": mod.params["log_p"],
            "se":  mod.std_errors["log_p"],
        })
    return pd.DataFrame(out)
```

And a barebones structural break check at a candidate date `t_star`:

```python
# Chow-style F-test on a known break
import statsmodels.api as sm

def chow(y, X, t_star):
    full   = sm.OLS(y, X).fit()
    pre    = sm.OLS(y[:t_star], X[:t_star]).fit()
    post   = sm.OLS(y[t_star:], X[t_star:]).fit()
    rss_f, rss_p, rss_q = full.ssr, pre.ssr, post.ssr
    k, n = X.shape[1], len(y)
    F = ((rss_f - (rss_p + rss_q)) / k) / ((rss_p + rss_q) / (n - 2*k))
    return F, 1 - sm.stats.stattools.f.cdf(F, k, n - 2*k)
```

For unknown break dates wrap the inner call in a scan and apply the Andrews critical values; for full Bai-Perron use `ruptures` in Python or `strucchange` in R. For Bayesian online detection, `bayesian_changepoint_detection` runs but is overkill for a weekly retail panel.

## Regime-switching demand

When the demand *shape* flips rather than the elasticity drifting, Markov-switching is the natural model. Define $s_t \in \{1, \ldots, K\}$ with transition matrix $P$, and let

$$ \log q_t = \alpha_{s_t} + \varepsilon_{s_t} \log p_t + \beta_{s_t}' x_t + u_t, \quad u_t \sim \mathcal{N}(0, \sigma_{s_t}^2). $$

Estimate by EM or HMC. Output is regime-specific elasticities plus a smoothed posterior $\Pr(s_t = k \mid \text{full sample})$, letting you say "the lockdown regime ran from week 11 to week 23 of 2020, posterior 0.85."

Grocery in March 2020 is the textbook case. Pasta wasn't a more inelastic SKU; pasta was in a different regime where households were stockpiling and price was barely a signal. By June, pasta was back. A $K=2$ Markov-switching model (normal vs. stockpile) recovers this cleanly. A smoothly drifting time-varying $\varepsilon_t$ does not — it over-smooths the entry to and exit from the regime.

Choose $K$ small (2-3) on substantive grounds: normal, stress, possibly promotional. With $K = 6$ you are fitting noise and the regimes are not interpretable.

## Inflation-specific issues

The 2021-2023 episode broke pricing models in ways that deserve separate treatment.

**Nominal vs. real prices.** Most pipelines work in nominal prices. At 8% YoY inflation a "5% price increase" is a real *cut* of 3%. Consumers shift from money-illusion toward real-price-sensitivity as inflation becomes salient. Below ~4% YoY nominal works; above it, deflate by a category-relevant index (CPI for food, BLS apparel index for apparel) before modeling, then re-inflate.

**Menu costs.** Bils-Klenow and the subsequent literature show firms change prices rarely outside high-inflation episodes, then much more frequently inside them. When price changes accelerate, the DGP for price itself has changed, feeding back into elasticity estimates via the simultaneity channel from Chapter 1 (→ Ch. 1).

**Indexation.** B2B and subscription contracts often contain CPI escalators. During inflation these fire, generating pseudo-exogenous price moves that look like a beautiful instrument — they are, *for those contracts*, and not for any other product. Do not generalize.

**Consumers paying attention.** The deepest inflation-era effect is that the share of consumers actively shopping on price rises. Elasticity tightens for the median SKU, then loosens with a one-to-three-year lag after inflation eases. Documented in recent IO work (Cavallo et al. 2024) and the empirical regularity most pricing teams underestimate.

## The COVID case study

What broke for RetailCo in 2020-2021, in order of severity.

Synthetic controls from Chapter 6 (→ Ch. 6) lost their pre-period match overnight. A six-DMA test launched in March 2020 with a 2019 pre-period was untouchable for inference — donors and treated diverged on lockdown timing, school closures, out-migration. Tests with a pre-period spanning the break produced decorative numbers.

The BLP demand systems from Chapter 5 (→ Ch. 5) had stale random-coefficient distributions. The 2019 customer mix wasn't the 2020 customer mix (older customers exiting physical retail, younger entering pantry-loading), and the BLP machinery had no way to re-estimate fast enough.

Elasticity tightened sharply in essentials March-June 2020, then loosened. In apparel the opposite: $\varepsilon$ moved toward $-3$ to $-4$ as discretionary demand collapsed and only deal-seekers were left. Both reverted partly by Q4 2020 and largely by Q2 2021.

Supply bullwhip confounded any test in 2020-2021. Stockouts moved as much volume as price did; teams attributing quantity changes mechanically to their own price actions were wrong, often by sign. The diagnostic: drop weeks with fill rate below 90% from the elasticity window.

The lesson is not "we should have predicted COVID." It is that any sufficiently dense pricing pipeline should ask, every week: does the current data look like the data the production model was trained on? If not, fall back. Teams that did fell back to category-level rule-based pricing and protected real money.

## What goes wrong

**Chasing noise.** A 26-week rolling elasticity has standard errors wide enough to flag a "regime change" every six months. Require persistent movement across several windows and corroboration from out-of-sample MAE before declaring a break.

**Over-fitting the recent regime.** Throwing out old data and refitting on new is right *only if the old regime won't return*. For COVID, the right call by late 2021 was that the old regime had partly returned and the 2020-only model was itself now stale. Maintain two competing estimates — long history and recent regime — and use the gap to size uncertainty (→ Ch. 11).

**Forgetting that regimes revert.** Markov-switching captures this; rolling and random-walk state-space do not. If the structural story is "stress regime that ends," don't use a model that assumes drifting forever.

**Treating lifecycle drift as random walk.** A new category isn't drifting randomly — it's moving along a diffusion S-curve. A random-walk Kalman will track and then project the drift forward indefinitely; the correct model has a mean-reversion target.

**Believing the model on the day of the break.** The week of the break is the week the model is least trustworthy. If your detector fires, widen uncertainty intervals rather than retrain on a sample of three.

## Worked example: RetailCo apparel through 2018-2024

Six years of weekly DMA-level apparel sales, with a coupon instrument from Chapter 2. A 26-week rolling IV estimate of $\varepsilon_t$, with parallel Bai-Perron break detection on the same window.

Illustrative trajectory:

| Period | $\hat\varepsilon_t$ | Notes |
|---|---|---|
| 2018 Q1 – 2019 Q4 | $-1.4$ to $-1.7$ | Stable; production model trained here |
| 2020 Q1 (Mar-Apr) | $-3.1$, CI [-4.2, -2.0] | Discretionary collapse; Bai-Perron flags break at week 12 of 2020 |
| 2020 Q3 – 2021 Q2 | $-2.6$ to $-2.0$ | Partial reversion; still elevated vs. pre-COVID |
| 2021 Q3 – 2021 Q4 | $-1.6$ | Functionally back to 2019 baseline |
| 2022 Q2 – 2023 Q1 | $-2.1$ to $-2.4$ | Inflation episode; second break detected at week 18 of 2022 |
| 2023 Q3 – 2024 Q4 | $-1.7$ | Relaxation back toward baseline as inflation eases |

Two structural breaks, both flagged by Bai-Perron within four weeks of the substantive events. The rolling estimate caught both with a one-window lag. A Kalman filter with marginal-likelihood-tuned $\sigma_\eta$ caught the same breaks five to eight weeks earlier and is the right production tool. The Bayesian online change-point detector caught the 2020 break at week 14 — not meaningfully faster than the rolling-MAE spike, and a lot more code.

Production should track the rolling estimate as a *health metric* (the elasticity health check), trigger an investigation when it moves more than two pre-period standard deviations from baseline for three consecutive windows, and during investigations widen uncertainty in the decision layer (→ Ch. 11) rather than acting on a point estimate. A team without this monitoring is, structurally, betting that the world does not change. It changes about every three years.

The harder question Chapter 11 takes up: if you know $\varepsilon_t$ shifts and you carry a posterior over it, the decision is no longer "use the point estimate." Committing to a single number is a choice with costs you can quantify; carrying a distribution makes the math heavier but the pricing more robust to exactly the failures in this chapter (→ Ch. 11). The complementary half is online — closing the loop against realized sales so drift is caught in production rather than at the next quarterly review (→ Ch. 12).

## Key references

- [Chow, G. (1960). Tests of equality between sets of coefficients in two linear regressions. Econometrica.](https://www.jstor.org/stable/1910133) — The original break test. Still the right starting point when the break date is known.
- [Bai, J., Perron, P. (1998). Estimating and testing linear models with multiple structural changes. Econometrica.](https://www.jstor.org/stable/2998540) — Multiple unknown break dates. The right diagnostic to run annually on production pricing models.
- [Hamilton, J. (1989). A new approach to the economic analysis of nonstationary time series and the business cycle. Econometrica.](https://www.jstor.org/stable/1912559) — Markov-switching, the foundational reference for regime-switching demand.
- [Adams, R., MacKay, D. (2007). Bayesian online changepoint detection.](https://arxiv.org/abs/0710.3742) — The sequential Bayesian detector. Read it; use a rolling window anyway.
- [Cavallo, A., Lippi, F., Miyahara, K. (2024). Inflation and misallocation in New Keynesian models.](https://www.nber.org/papers/w31922) — Recent macro-IO evidence on the elasticity-attention channel during the 2021-2023 inflation episode.
- [`ruptures` — change-point detection in Python.](https://centre-borelli.github.io/ruptures-docs/) — The practical library for Bai-Perron and friends.
- [`statsmodels` Markov-switching models documentation.](https://www.statsmodels.org/stable/examples/notebooks/generated/markov_regression.html) — Hamilton-style switching, production-ready Python.

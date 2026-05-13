# 4. Weak Instruments — Diagnosing and Surviving

## The job you've been handed

You ran the coupon campaign from Chapter 2. The numbers came back yesterday. Your first-stage F is $12$, your IV elasticity is $\hat\varepsilon_{IV} = -2.3$ with a standard-error-based 95% CI of $[-3.4, -1.2]$, and the pricing team wants to use it to justify cutting list price on the SKU next quarter. The F is above 10, so you remember someone at grad school saying you're fine. Are you?

Almost certainly not. The "F > 10" rule is the most-cited wrong number in applied econometrics. This chapter is about what to check instead, and what to do — including what to say out loud — when the check fails.

## The core idea

A 2SLS estimator is, in the one-instrument one-endogenous-regressor case, a ratio:

$$ \hat\varepsilon_{IV} = \frac{\mathrm{Cov}(z, \log q)}{\mathrm{Cov}(z, \log p)}. $$

The denominator is your first stage. If $z$ — the coupon assignment, or the cost shock, or the kink (→ Ch. 3) — barely moves $\log p$, you are dividing a noisy numerator by a denominator that is itself a small noisy number near zero. Ratios with denominators near zero are the canonical statistical horror story: heavy-tailed, biased toward whatever else is correlated with the numerator (which here is OLS, the very thing IV was supposed to fix), and equipped with confidence intervals that are wrong in ways the standard formula cannot detect.

"Weak instrument" is a precise version of this complaint. It means $\pi_1$ in the first stage is *statistically* close to zero relative to the noise, even if it is *substantively* not zero. A significant first-stage F doesn't save you. A significant *second*-stage t-stat doesn't save you either — under weak instruments, that t-stat comes from a sampling distribution that doesn't look anything like a normal.

With a weak first stage, $\hat\varepsilon_{IV}$ is biased toward $\hat\varepsilon_{OLS}$ in finite samples — the whole point was to escape OLS — and the standard-error-based CI undercovers, sometimes badly (nominal 95% can be 60% or worse). Adding "more instruments" makes things worse, not better, if they are also weak.

## Why F > 10 is wrong

The famous threshold is from Staiger and Stock (1997), who showed that in a setting with **one endogenous regressor, one instrument, homoskedastic errors, and no clustering**, a first-stage F above roughly $10$ keeps the relative bias of 2SLS below $10\%$ of the OLS bias. Useful! But every clause in that sentence matters.

The bias you tolerate is a choice. For $5\%$ relative bias, the threshold is closer to $20$. With two endogenous regressors and three instruments, it can be $20$, $40$, or higher depending on the configuration. If your errors are heteroskedastic — which they are in any pricing problem worth modeling — the *non-robust* F isn't the right statistic in the first place, and comparing it to $10$ is comparing the wrong number to a threshold derived under assumptions you've already violated.

"F > 10" became a folk talisman, repeated by people who had not read the original paper, applied to settings the original paper did not cover. Treat it as a signpost that something *might* be okay, and as no protection at all when it's not.

## The effective F (Olea-Pflueger)

The modern replacement is the **effective F-statistic** of Montiel Olea and Pflueger (2013). It adjusts the first-stage F for heteroskedasticity and clustering, and the threshold you compare it to is tabulated as a function of how much *worst-case bias* you are willing to accept (the "Nagar bias") and the number of instruments and endogenous regressors.

In a one-instrument one-endogenous case with clustered errors, the threshold for $10\%$ worst-case bias is around $23$; for $5\%$ bias, around $37$. These are not the kind of numbers people quote in papers. They should be.

```python
from linearmodels.iv import IV2SLS

res = IV2SLS(dependent=df["log_q"],
             exog=df[["const"] + x_cols],
             endog=df["log_p"],
             instruments=df[["z"]]).fit(cov_type="clustered",
                                         clusters=df["customer_id"])

# Effective first stage diagnostics — heteroskedasticity-robust,
# cluster-robust, and reported against Olea-Pflueger thresholds.
print(res.first_stage)
```

In Stata the canonical command is `weakivtest` (Pflueger and Wang). In R, `ivreg` plus `ivDiag`. Whichever you use, the right reporting unit is "effective F = X, compared to Olea-Pflueger threshold of Y for $\tau\%$ bias" — not "F = X, F > 10, we're fine."

For the Chapter 2 coupon experiment with F = 480, you are fine. For the hook at the top of this chapter — F = 12, clustered errors, one weak instrument — you are *not* fine. The next section is what to do about it.

## The Anderson-Rubin test and AR confidence sets

The single most important fact about weak-instrument inference, which most practitioners do not know:

**Anderson-Rubin (AR) inference has correct coverage no matter how weak the instrument is.**

Anderson and Rubin (1949) tested a specific value $\varepsilon_0$ of the structural parameter by checking whether $z$ predicts $\log q - \varepsilon_0 \log p$. Under the null that $\varepsilon = \varepsilon_0$ and exclusion, $z$ should be uncorrelated with this residual. You can run that test for every candidate $\varepsilon_0$, and the set of values you fail to reject is your AR confidence set.

This set has correct frequentist coverage at any sample size and any first-stage strength. It does not require the instrument to be strong. It does not assume the IV estimator is well-behaved. It does not require asymptotics in $\pi_1$.

What it gives you, in exchange, can be ugly. The AR confidence set is **not always an interval** — it can be a union of disjoint intervals, the whole real line, or empty (empty means the data rejects the model itself, usually an exclusion violation). When the instrument is weak, the AR set is often *unbounded*. That is the correct answer: an unbounded AR set is the statistical sentence "the data do not pin down $\varepsilon$ at all," and it is the truthful summary of a weak-instrument situation.

Uncomfortable to report. Your slide deck wants $\hat\varepsilon = -2.3 \pm 1.1$. The honest answer in the hook is closer to $\varepsilon \in (-\infty, -0.4] \cup [3.1, \infty)$ — "we can rule out a narrow band around the OLS estimate, and nothing else." The pricing team will not be happy. They will be substantially less happy in six months when they cut prices on five SKUs based on point estimates that were nonsense.

Andrews, Stock, and Sun (2019) and the Annual Review piece by Andrews, Stock, and Sun ("A Practical Guide to Weak Instruments") are the modern reference. Their recommendation, which I endorse: **report AR confidence sets always, and report 2SLS point estimates and standard CIs only when the effective F clears the Olea-Pflueger threshold for the bias you're willing to tolerate.** If those two reports disagree, the AR set is right and the 2SLS report is wrong.

```python
# Anderson-Rubin confidence set via grid inversion.
# linearmodels >= 5 has built-in AR inference;
# below is the conceptual shape.

import numpy as np
from scipy.stats import chi2

grid = np.linspace(-6, 2, 801)
ar_set = []
for eps_0 in grid:
    resid = df["log_q"] - eps_0 * df["log_p"]
    # Test whether z predicts resid (controls partialled out).
    stat = ar_statistic(resid, df["z"], controls=df[x_cols])
    if stat < chi2.ppf(0.95, df=1):  # one instrument
        ar_set.append(eps_0)

# ar_set is the 95% AR confidence set. Print min/max,
# and check for disjoint pieces.
```

## Many weak instruments: JIVE and LIML

The setting changes when you have *many* instruments — common in BLP-style demand systems (→ Ch. 5) where instruments are functions of other products' characteristics, or in shift-share designs with dozens of industry shifters.

2SLS has a known "many instruments" bias: even when each instrument is individually exogenous, more instruments mechanically improve first-stage fit, which causes the predictions to absorb the very endogeneity you were trying to instrument out. With $K$ instruments and sample size $n$, the bias is roughly $K/n$ times the OLS bias. $K = 50$, $n = 1{,}000$: you've recovered a meaningful chunk of OLS.

Two standard fixes:

- **LIML** (Limited Information Maximum Likelihood) is approximately median-unbiased under many weak instruments, where 2SLS is biased toward OLS. The price is heavier tails. Default in `linearmodels` via `IVLIML`.
- **JIVE** (Jackknife IV, Angrist-Imbens-Krueger 1999) constructs the first-stage prediction for observation $i$ using all observations *except* $i$. This mechanically removes the own-observation leakage that drives 2SLS bias. There are several modern bias-corrected variants (UJIVE, IJIVE).

For pricing problems with a single experimental instrument these are overkill. They matter when you walk into Chapter 5 with a BLP-style stack of cost shifters, product-characteristic instruments, and rival-firm covariates. If your final 2SLS uses more than a handful of instruments per endogenous regressor, switch to LIML and report both.

## Recentered IV (Borusyak-Hull)

The last few years have produced a genuinely new idea for a class of "instruments" that previously had to be hand-waved into validity: shift-share designs, simulated instruments, network instruments, and other constructions where the instrument is built from non-random ingredients.

The Borusyak-Hull insight (with follow-on papers with Jaravel) is that many such instruments are correlated with the residual not because the *shock* is endogenous, but because the *exposure weights* are. The fix: **recenter** the instrument by subtracting its expectation under the design that generated the random component, holding exposure fixed:

$$ \tilde z_i = z_i - \mathbb{E}[z_i \mid \text{exposure}], $$

where the expectation is computed by simulation, often via permutations of the random shock component over the units that could have received it. The recentered instrument $\tilde z_i$ is uncorrelated by construction with anything that depends only on exposure, which is where most of the endogeneity hid.

For pricing this matters in three places:

- **Shift-share cost instruments.** Firms differ in input mix (exposure); world commodity prices move (shock). Cost shocks $\times$ exposure shares look like a valid instrument for price, but the shares are correlated with other firm characteristics. Recentering against simulated reallocations of the commodity shocks recovers a valid instrument.
- **Hausman instruments** (price of the same SKU in other markets). Classic case where exposure (which markets you operate in) is correlated with demand. Recentering against placebo market assignments is the modern approach.
- **BLP-style instruments** built from rival product characteristics. Endogenous if firms locate strategically in product space. Recentering against simulated product-space configurations addresses this (→ Ch. 5).

What's exciting: a lot of empirical work using shift-share or rival-characteristic instruments quietly relied on assumptions nobody was checking. Recentering gives you a constructive way to *make* those instruments valid, often without changing the headline estimate, turning "trust me" into "here's the procedure." What's not: it requires specifying the design that generates the random component — sometimes obvious, sometimes a research project of its own. And recentering does not solve weak instruments. A recentered weak instrument is still weak; you still run effective F and AR on top.

The big-picture point: the field is moving from "is this instrument exogenous?" (Yes / No / shrug) to "what is the design under which this instrument's random component varies, and have we recentered against it?" That second question is auditable. It is also a lot more work.

## When AR also breaks

AR is correct under exclusion and the model you wrote down. If you have *partial identification* — for instance, the IV identifies bounds on $\varepsilon$ rather than a point — even AR can mislead: it tests a sharp null, while your target is a set. Andrews and Soares (2010), and Andrews and Mikusheva (2016) for high-dimensional or non-standard settings, give procedures robust to partial identification. Heavier machinery than most practitioner problems need. Bookmark and reach for them when a model doesn't point-identify even under strong instruments.

## What goes wrong

The recurring mistakes I see, in roughly the order they happen:

- **Reporting F = 12 and stopping.** The non-robust F is the wrong object; effective F is the right one; even effective F doesn't tell you about coverage by itself.
- **Using 2SLS standard errors when the effective F is borderline.** Those SEs assume approximate normality of the IV estimator; under weak instruments it isn't. Quoting them anyway is one of the most common ways credible IV studies turn out wrong.
- **Adding instruments to "boost the F".** Weak instruments compound — one strong and three weak performs worse than the one strong alone.
- **Reporting 2SLS when the AR set is unbounded.** The practitioner sin. If the AR set is the whole real line, the data don't identify $\varepsilon$; reporting a number with a fake CI is dishonest, even accidentally.
- **Not knowing which complier population you're talking about.** Weak first stages often imply a small complier subpopulation. If 8% of customers redeemed, your IV estimate, even if unbiased, is the elasticity of that 8% (→ Ch. 7).

## Worked example: RetailCo's low-redemption campaign

Cousin to the Chapter 2 example. RetailCo runs a 15%-off coupon on a $\$45$ home-goods SKU, audience 200K customers. Redemption rate comes in at $4\%$ — a fraction of the headphones campaign. The pricing team wants the elasticity.

First-stage regression of realized log price on coupon assignment, clustered at customer level. $\pi_1 \approx 0.04 \cdot \log(0.85) \approx -0.0065$. Effective F = 9.2, below the Olea-Pflueger threshold of roughly $23$ for $10\%$ worst-case bias.

2SLS point estimate: $\hat\varepsilon_{IV} = -1.8$, standard CI $[-2.9, -0.7]$. Tempting.

AR 95% confidence set on a grid from $-8$ to $+2$: $(-7.5, -0.1) \cup (1.4, \infty)$. Disjoint and unbounded. The data are consistent with anything from a deeply elastic demand curve to a wildly upward-sloping one. The point estimate is in the AR set, but so is essentially everything else.

What you report to the pricing team:

1. First stage was weak. Redemption $4\%$; effective F $9.2$ vs. threshold $23$.
2. The AR-valid 95% confidence set is essentially the whole real line. *We cannot estimate elasticity from this experiment.*
3. The 2SLS point estimate is $-1.8$; we are explicitly **not** reporting a CI from the 2SLS formula, because under this first stage that CI is known to be wrong.
4. Recommended action: re-run at deeper discount depths, pool with prior campaigns under a hierarchical model (→ Ch. 7), or run a geo test (→ Ch. 6). Do not change list price on this estimate.
5. If the decision cannot wait, push the unbounded uncertainty into the decision framework rather than collapsing it (→ Ch. 11). A pricing rule robust to $\varepsilon \in (-7, -0.1)$ is far more conservative than one tuned to $\varepsilon = -1.8$, and that conservatism is correct here.

The headphones campaign in Chapter 2 had F = 480 and a tight AR set. This one has F = 9 and an unbounded AR set. Both look identical in slide-deck form ("ran a coupon, got a point estimate"); they are not equivalent for decision-making, and reporting them as if they were is how organizations end up trusting numbers that should never have left the notebook.

## Practitioner playbook

When someone hands you an IV estimate — whether it's a colleague's or yesterday's you — run this checklist before saying anything else:

1. What's the instrument? Coupon? Cost shock? Kink (→ Ch. 3)? Shift-share? Get the actual variable, not the verbal description.
2. What's the first-stage coefficient and effective F? Cluster-robust. Compared to which Olea-Pflueger threshold and for what bias tolerance?
3. What's the AR confidence set? Is it an interval? Is it bounded? Does it contain the OLS estimate?
4. If there are multiple instruments: is overidentification rejected (Hansen J)? How many instruments per endogenous regressor?
5. If shift-share or simulated: is it recentered? Against what design?
6. Who are the compliers? What share of the population? Is their elasticity what you'd actually use to set the price?
7. If the answer to (3) is "unbounded": don't price on it. Go back to the design.

Steps 2 and 3 are non-negotiable. Steps 4-6 are non-negotiable when the setup calls for them. Step 7 is the one practitioners get wrong most — and the one with the biggest dollar consequences.

## Key references

- [Anderson, T. W., Rubin, H. (1949). Estimation of the parameters of a single equation in a complete system of stochastic equations. Annals of Mathematical Statistics.](https://www.jstor.org/stable/2236582) — The original weak-instrument-robust test. Pre-dates the term "weak instrument" by half a century.
- [Staiger, D., Stock, J. (1997). Instrumental variables regression with weak instruments. Econometrica.](https://www.jstor.org/stable/2171753) — Where the F > 10 number comes from, and where its limitations are explicitly stated.
- [Olea, J. L., Pflueger, C. (2013). A robust test for weak instruments. Journal of Business & Economic Statistics.](https://www.tandfonline.com/doi/abs/10.1080/00401706.2013.806694) — The effective F. The replacement, not a supplement.
- [Andrews, I., Stock, J., Sun, L. (2019). Weak instruments in instrumental variables regression: theory and practice. Annual Review of Economics.](https://www.annualreviews.org/doi/10.1146/annurev-economics-080218-025643) — The single most useful reference for a practitioner. Read this before reading anything else on this page if you only have time for one.
- [Angrist, J., Imbens, G., Krueger, A. (1999). Jackknife instrumental variables estimation. Journal of Applied Econometrics.](https://onlinelibrary.wiley.com/doi/10.1002/(SICI)1099-1255(199901/02)14:1%3C57::AID-JAE501%3E3.0.CO;2-G) — JIVE for many-weak-instruments. Relevant when you wander into Chapter 5.
- [Borusyak, K., Hull, P. (2024). Non-random exposure to exogenous shocks. Econometrica.](https://www.econometricsociety.org/publications/econometrica) — The recentered-IV paradigm. Not optional reading if you use shift-share or simulated instruments.
- [linearmodels — IV diagnostics](https://bashtage.github.io/linearmodels/iv/iv.html) — Python implementation including effective F and AR-style tests.
- [Pflueger, C., Wang, S. (2015). A robust test for weak instruments in Stata. Stata Journal.](https://journals.sagepub.com/doi/10.1177/1536867X1501500113) — `weakivtest` command, the Stata side of the Olea-Pflueger machinery.

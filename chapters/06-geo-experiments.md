# 6. Geo Experiments & Synthetic Control for Price Tests

## The job you've been handed

RetailCo's pricing team wants to test a 10% price increase on a portfolio of mid-market apparel SKUs. Legal kills the customer-level design: charging two customers in the same market different posted prices for the same item is a regulatory problem. The coupon trick from Chapter 2 (→ Ch. 2) is also out — this is a *price increase*, and "we'll randomize who gets the higher price" has no legal cover at all. The CMO adds that the brand will not survive a TikTok video of two customers in the same store paying different prices for the same denim.

You cannot randomize at the customer level. You can, with some pain, randomize *where* the new price shows up. Texas markets get the increase; California stays flat; you compare. This chapter is about the methods that turn that contrast into an elasticity, and the ways they break.

## The core idea

The unit of randomization moves from the customer to the *geography* — a DMA, a metro, a state, a postal-code cluster. Within a treated geo every customer sees the same (new) price; within a control geo every customer sees the same (old) price. The cross-geo comparison of $\log q$ is your causal estimate.

Two regimes. **Geo RCT**: enough markets and enough operational freedom that you can actually randomize assignment — a cluster-randomized trial. **Synthetic control**: one or a handful of treated markets, because the legal regime varies by state, or you can only flip the price in a few places, or the test was run by accident and you can only analyze after the fact. No random assignment to exploit. Instead you *build* a counterfactual control out of weighted donor markets that tracked the treated unit pre-period.

The geo RCT identifies the average elasticity in your markets. The synthetic control identifies the effect *in the treated unit*, conditional on the donor pool resembling it in ways that matter. Both buy you something coupon experiments can't: variation in *posted prices*, applied at or above current price, not below — fixing the downside-only problem from Chapter 2.

## Method 1: cluster-randomized geo experiment

Suppose RetailCo has 24 candidate markets (DMAs, say) of roughly comparable size. Randomize 12 to treatment, 12 to control. Push the 10% price increase live in the treated DMAs for eight weeks. The estimator is, in its simplest form,

$$ \log q_{it} = \alpha_i + \delta_t + \tau \cdot D_{it} + u_{it}, $$

with $\alpha_i$ market fixed effects, $\delta_t$ time fixed effects, $D_{it}$ the treatment indicator, and $\tau$ the average treatment effect on log-quantity. Divide by the log price change to get elasticity:

$$ \hat\varepsilon = \frac{\hat\tau}{\Delta \log p}. $$

Standard errors cluster at the market level. The catch is the unit count: 24 markets is 22 degrees of freedom and a lot of unobserved between-market variance. You will get confidence intervals on $\hat\varepsilon$ wide enough to flip pricing decisions. If first-stage price compliance is weak — markets that "got" treatment but only partially rolled it out — the effective price variation drops and the inference problem from Chapter 4 (→ Ch. 4) reappears in geo form.

Why this works at all: markets are *approximately* independent. A Houston shopper is not also a Phoenix shopper. Why it doesn't always work: online substitution (a customer in treated Texas can use a VPN, ship to a relative in California, or order from a competitor); central warehousing that contaminates control via inventory routing; national media overriding DMA-level prices; and PR risk from journalists noticing different prices in different markets.

Geo RCT works cleanly for businesses with strong geographic segmentation — physical retail, regulated industries, on-the-ground services. For an online retailer like RetailCo, contamination is real. Augment with cross-checks: did the *online* fraction of sales rise in treated DMAs (in-DMA customers routing around)? Did neighboring untreated DMAs see a sales lift (spillover)?

## Method 2: synthetic control (Abadie, Diamond, Hainmueller 2010, 2015)

When you cannot randomize — only one or two treated units — the original SC idea is to construct a weighted average of donor markets matching the treated unit's pre-period trajectory. Let $Y_{1t}$ be log sales in the treated unit at time $t$, and $Y_{jt}$ for $j = 2, \dots, J+1$ in $J$ donor markets. Choose weights $w_j \geq 0$ with $\sum_j w_j = 1$ to minimize

$$ \sum_{t < T_0} \left( Y_{1t} - \sum_j w_j Y_{jt} \right)^2, $$

possibly with covariate matching alongside. The post-period treatment effect is

$$ \hat\tau_t = Y_{1t} - \sum_j w_j Y_{jt}, \quad t \geq T_0. $$

The convex-combination restriction does a lot of work. The counterfactual must lie in the convex hull of donor trajectories — that rules out arbitrary extrapolation, and it is also why the method fails when the treated unit is on the *edge* of the donor distribution (a uniquely large or demographically skewed market). No convex combination of the other 49 states matches California's retail trajectory; weight piles up on one or two donors and the post-period gap is dominated by their idiosyncratic shocks.

Inference is via permutation: pretend each donor was treated, build the placebo distribution of post-period gaps, ask whether the real gap sits in the tail. With 20 donors you get p-values in increments of 0.05. With six donors (RetailCo's Texas markets) the placebo distribution is too coarse to support significance claims — you are doing descriptive comparison, dressed up.

```python
# pysyncon - shape only
from pysyncon import Dataprep, Synth

dp = Dataprep(
    foo=panel_df,
    predictors=["pop", "median_income", "online_share"],
    predictors_op="mean",
    dependent="log_sales",
    unit_variable="market",
    time_variable="week",
    treatment_identifier="houston",
    controls_identifier=donor_markets,
    time_predictors_prior=range(0, 52),
    time_optimize_ssr=range(0, 52),
)
synth = Synth()
synth.fit(dataprep=dp)
synth.weights()        # which donors carry the counterfactual
synth.gap_plot()       # pre + post gap with placebos
```

The two questions every synthetic control answer turns on: which donors did you include in the pool, and are you sure your pre-period match is informative about the post-period? Both are judgment calls dressed as algorithms.

## Method 3: synthetic DiD (Arkhangelsky et al. 2021)

SDiD is the modern default. It is a hybrid: synthetic-control weights on units, DiD-style weights on time periods, two-way fixed effects on the reweighted panel. Pure SC demands exact pre-period matching (often impossible); pure DiD demands parallel pre-trends (often violated). SDiD relaxes both by partially matching and partially differencing.

$$ \hat\tau^{sdid} = \arg\min_\tau \sum_{i,t} \hat\omega_i \hat\lambda_t \left( Y_{it} - \alpha_i - \beta_t - \tau D_{it} \right)^2, $$

with unit weights $\hat\omega_i$ chosen so the weighted control group's pre-period is parallel to the treated unit's, and time weights $\hat\lambda_t$ down-weighting pre-periods that look least like the post-period. The original paper shows it dominates both SC and DiD in simulations and in three canonical applications, and the dominance survives in most pricing settings I have seen.

Two wins: you can have multiple treated units (pure SC handles this awkwardly), and inference has a well-behaved jackknife/bootstrap unlike SC's permutation. The cost: you lose the clean "weights I can show the executive" property. SDiD weights are harder to defend in a pricing review than "we matched Houston to a weighted combination of Dallas-area DMAs."

## Method 4: augmented synthetic control (Ben-Michael, Feller, Rothstein 2021)

The convex-hull problem is SC's central failure. ASC allows weights outside the simplex *plus* an outcome-model bias correction:

$$ \hat\tau^{asc}_t = (Y_{1t} - \hat Y^{sc}_{1t}) - (\hat m(X_{1t}) - \sum_j w_j^{sc} \hat m(X_{jt})), $$

where $\hat m$ is a regression predictor of the outcome. When the SC fit is good, $\hat m$ contributes little. When the SC fit is bad — California vs. a convex combination — the outcome model picks up the residual bias.

ASC is the right reach when your treated unit is on the boundary of the donor distribution and you would otherwise drop it. Bias correction can over-correct; report both raw SC and ASC and reconcile.

## Method 5: two-step synthetic control for marketing/pricing events (Cavallo, Cavaliere, Christofides 2023)

The recent Cavallo et al. paper targets exactly our setting — a pricing intervention applied to a known geography with worries about contamination, anticipation, and short post-periods. The two-step procedure builds the SC on a *pre-pre* period (excluding the months immediately before treatment, to defang anticipation), validates the match on the intermediate window, *then* measures the post-period effect. The validation step distinguishes it: a good pre-period fit can still fail out of sample, and the intermediate check tells you whether the donor mix is structurally stable. Reach for it when you suspect markets shifted relative weights right before treatment.

## Tooling: GeoLift and GeoExperiment

Meta's [GeoLift](https://facebookincubator.github.io/GeoLift/) and Google's CausalImpact / GeoExperiment are the practitioner tools most pricing teams reach for. Both wrap SC-style estimators in a workflow that includes power simulation, market selection, and post-test inference. Both are widely used and widely misunderstood.

What they do well: GeoLift looks at your historical panel, suggests treatment/control assignments that maximize power for a given budget, and produces simulation-based confidence intervals appropriate for small-N geo experiments. CausalImpact provides Bayesian credible intervals from a structural time series counterfactual.

What they hide. **Pool selection**: both take the candidate market pool as given. Bad donors in, bad estimates out. Neither will tell you that apparel in Austin behaves nothing like the rest of Texas because of UT's enrollment cycle. **The pre-trends assumption is buried**: GeoLift's underlying estimator is an ASC variant; if your pre-period match is poor it will still hand you a number with mild warnings. **Cross-market spillover**: neither tool models online substitution between treated and control DMAs, so if 8% of treated-DMA sales route to control DMAs the treatment effect is silently biased toward zero. **Power assumes the intervention size you specify**: if GeoLift says you can detect a 5% lift with 12 markets at 80% power, ask what the MDE is at the *realistic* effect size — for elasticity-style price tests, often 2-3%, not 5%.

The tools are useful. Treat them as scaffolding, not oracles.

## What goes wrong

**Cross-market arbitrage.** The biggest threat in e-commerce. Customers in a treated DMA who notice the price increase can use a VPN, change shipping address, or order from a competitor that prices nationally. The treatment effect on RetailCo's *DMA-level* sales is the price elasticity *plus* the substitution-to-arbitrage effect; you cannot separate them from sales data alone. Track session geolocation vs. shipping address mismatch, monitor competitor share in treated DMAs, accept the bias and bound it.

**Interference via supply.** A regional DC serves multiple DMAs. If treated demand drops and the central planner reduces replenishment, control DMAs see fewer stockouts and *their* sales rise — biasing the difference away from the truth.

**Donor-pool selection bias.** "Pick donors that look like the treated unit on pre-period sales" is not neutral: you are conditioning on a noisy outcome, and donors that happened to track the treated unit by chance will mean-revert post-period, biasing $\hat\tau$ away from zero. Match on covariates that are *causally upstream* of sales (income, demographics, channel mix) rather than on lagged sales alone.

**Anticipation effects.** Leaked or pre-announced price changes move demand before $T_0$. SC absorbs the movement into baseline and biases the post-period gap.

**Panel attrition.** Markets close, stores remodel, SKUs stock out. SC and SDiD assume balanced panels; libraries silently drop markets with missing weeks, and the drops are not random.

**COVID-era trend breaks.** A pre-period spanning 2019-2021 contains a structural break the model does not know about. Any synthetic match fit through that window is fitting noise. For tests in 2023-2026, either start the pre-period in 2022 or include explicit interaction terms for the COVID quarters and accept the loss of power (→ Ch. 10).

## Power: how many markets, how long pre-period

The painful answer first: for a 5% price test, with realistic week-level DMA noise and a one-year pre-period, you typically need on the order of 20-40 markets per arm to detect $\varepsilon = -1$ vs. $-2$ at conventional power. RetailCo has roughly 210 US DMAs; if apparel is concentrated in 50, you have headroom for one well-powered geo RCT per category per year, not per quarter.

Pre-period length matters in a non-monotone way. Too short and SC weights fit noise. Too long and you inherit structural breaks treated as baseline. Twelve to eighteen months of weekly data is a working default. Run a *placebo backtest*: pretend a random pre-period date was $T_0$, fit SC on data before it, check whether the placebo gap is small. If not, the real estimate isn't credible.

Power calculations should be done via simulation: take the historical panel, inject the effect size you expect, run the actual estimator hundreds of times. GeoLift's `GeoLiftPower` does this. Read the MDE at the *realistic* effect size, not the one that gives you a clean answer (→ Ch. 12 on holdout markets).

## Worked example: RetailCo's Texas apparel test

RetailCo selects six Texas DMAs (Houston, DFW, Austin, San Antonio, El Paso, Lubbock) for a 5% price increase on the spring apparel catalog. Legal signs off because pricing varies by *market*, not by *customer*, and other retailers in the category do the same. The test runs eight weeks; pre-period is 78 weeks of weekly DMA-level sales. The donor pool is the other 200 US DMAs, excluding border-state DMAs (OK, LA, AR, NM) on arbitrage grounds. Primary specification is SDiD across all six treated markets; per-market SC is the robustness check.

Illustrative results:

| Estimator | $\hat\tau$ (log $q$) | $\hat\varepsilon$ | 95% CI on $\varepsilon$ |
|---|---|---|---|
| Naive DiD (Texas vs. all non-Texas) | -0.041 | -0.84 | [-1.5, -0.2] |
| Per-market SC (median) | -0.083 | -1.70 | [-2.8, -0.6] |
| Synthetic DiD | -0.071 | -1.46 | [-2.1, -0.8] |
| ASC | -0.078 | -1.60 | [-2.6, -0.6] |

The naive DiD understates because Texas was on a slightly steeper pre-period sales trajectory than the national average (housing-led growth); not subtracting that trend pulls the estimate toward zero. SC and SDiD remove it. ASC adjusts for the imperfect Austin match (the UT cycle) and lands near SDiD.

The SDiD point estimate of $\varepsilon \approx -1.5$ is the headline. The confidence interval is wide enough that the pricing decision should not pretend otherwise — at $\varepsilon = -0.8$ the 5% hike is revenue-positive, at $\varepsilon = -2.1$ it is meaningfully revenue-negative. Report the interval, not the point.

Two honest caveats. The online sales share of these Texas DMAs is 38% and we have no direct measure of arbitrage; if even a third of that share is routing via address mismatch, the true elasticity is *less* elastic than $-1.5$ and the hike is more attractive than the headline. And the donor pool excluded border states by judgment, not by an algorithm; a reviewer who reincludes them gets a different number. Document the choice in the analysis plan, before running the estimator. The right next step is a second test, not a pricing decision: the SDiD output sets the prior for a follow-up geo RCT powered off the realized effect size, which feeds the decision framework in Ch. 11. We also do not try to identify heterogeneous elasticity across Texas customer segments here — there is no personalization to estimate (→ Ch. 7).

## Key references

- [Abadie, A., Diamond, A., Hainmueller, J. (2010). Synthetic control methods for comparative case studies. JASA.](https://www.tandfonline.com/doi/abs/10.1198/jasa.2009.ap08746) — The foundational paper. Read once.
- [Abadie, A., Diamond, A., Hainmueller, J. (2015). Comparative politics and the synthetic control method. AJPS.](https://onlinelibrary.wiley.com/doi/10.1111/ajps.12116) — The follow-up with the practitioner-facing inference and weight discussions.
- [Arkhangelsky, D., Athey, S., Hirshberg, D., Imbens, G., Wager, S. (2021). Synthetic difference in differences. American Economic Review.](https://www.aeaweb.org/articles?id=10.1257/aer.20190159) — The SDiD paper. Should be your default geo estimator.
- [Ben-Michael, E., Feller, A., Rothstein, J. (2021). The augmented synthetic control method. JASA.](https://www.tandfonline.com/doi/abs/10.1080/01621459.2021.1929245) — ASC; the right tool when no convex combination matches.
- [Cavallo, A., Cavaliere, G., Christofides, T. (2023). A two-step synthetic control method for marketing applications. Management Science.](https://pubsonline.informs.org/journal/mnsc) — Marketing/pricing-specific, with the validation step. Useful when anticipation is in play.
- [Meta GeoLift documentation.](https://facebookincubator.github.io/GeoLift/) — The most-used open-source tool for geo test design and analysis. Read the methodology page before trusting the wrapper.
- [Google CausalImpact.](https://google.github.io/CausalImpact/CausalImpact.html) — Bayesian structural time series alternative; widely used inside Google for marketing measurement.
- [pysyncon — Python implementation of SC, SDiD, ASC.](https://github.com/sdfordham/pysyncon) — The library the code sketch above uses.

# 3. When You Have No Instruments

## The job you've been handed

A category manager at RetailCo wants to reprice a line of mid-tier headphones. There is no experiment scheduled, no analyst has ever randomized a price on these SKUs, the supplier hasn't changed wholesale costs in eighteen months, and no tax law moved this year. You have three years of weekly sales and prices, a couple hundred SKUs in the category, customer-level features, and competitor price scrapes. The manager has a meeting Thursday. They want an elasticity.

This chapter is about what to do, and what to refuse to do.

## Honesty first

The single most important sentence in this book: **without an exogenous mover of price, you cannot point-identify the elasticity of demand from observational data. Full stop.** No amount of machine learning, no quantity of features, no flexibility in the functional form recovers identification that the data-generating process did not provide. The price you observe was chosen as a function of demand. Until something breaks that link, you are estimating a confounded mixture.

Practitioners often hope that "double machine learning" or "causal forests" or "do-calculus" fix this. They do not. What they fix is a *different* problem — finite-sample bias from naive plug-in estimators when you do have identification. Identification is upstream of all of them. If your causal DAG has an unobserved confounder, no estimator gets it back.

What modern methods *do* offer is one of three honest trades:

1. **Reduce the assumption burden** to selection-on-observables, and use flexible ML to make that assumption more credible than a hand-rolled regression would. (Double/debiased ML.)
2. **Deliver bounds, not points**, by refusing to assume what the data cannot tell you. (Manski-style partial identification.)
3. **Extract structural variation from the price-setting process itself**, when the firm's own rules create local exogeneity. (Nonlinear pricing, kink-based identification.)

Plus one widely-used method I will warn you off of unless you understand exactly what you are buying: **copula-based endogeneity correction.**

The order of this chapter mirrors how often the methods are actually useful at RetailCo: kinks > DML > bounds > copulas.

## Method 1: Nonlinear pricing identification (the underrated one)

When the firm sets prices according to a *schedule* with discontinuities — tiered plans, volume discounts, free-shipping thresholds, bulk-buy cliffs, fee tables — you can sometimes identify a *local* elasticity from the kink itself. The intuition: the slope of price as a function of some running variable changes at the threshold, but unobserved demand should not. So variation in marginal price around the kink is locally exogenous.

This is the Regression Kink Design logic, formalized in pricing contexts by Dalton (2014) and a small literature since. It is genuinely identification, not assumption-laundering.

When it works for RetailCo:
- **Free-shipping thresholds.** Orders below $50 pay shipping, orders above $50 do not. The "effective marginal price" of the next unit drops at the threshold. You can estimate elasticity from bunching and from quantity changes around the kink.
- **SaaS-style tiered plans** in any subscription product RetailCo offers.
- **B2B volume discount tables.** Step discounts at 100, 500, 1000 units.

When it doesn't:
- The kink has to be a feature the *customer* responds to, not just an internal accounting artifact. A wholesale tier the buyer never sees does not identify anything.
- You need enough mass near the threshold. Far-from-kink units identify nothing local.
- You are estimating a *local* elasticity at the kink — extrapolating it to a 30% price cut elsewhere in the schedule is its own modeling decision (→ Ch. 11).

The upside: this is one of the few methods that delivers a credible point estimate from observational data, with relatively transparent assumptions. If your product has a price schedule and someone hands you sales data, look for a kink before you look at anything else.

## Method 2: Double/debiased machine learning (DML)

The method everyone reaches for first, often correctly, often wrongly.

DML (Chernozhukov et al. 2018) assumes you can write demand as a partial-linear model:

$$ \log q = \varepsilon \log p + g(x) + u, \quad \log p = m(x) + v, $$

with $\mathbb{E}[u \mid x] = \mathbb{E}[v \mid x] = 0$. Crucially, this is *selection on observables*: conditional on $x$, the residual variation in price is unrelated to the residual variation in demand. The DML recipe:

1. Predict $\log q$ from $x$ using any ML model. Take residuals $\tilde q$.
2. Predict $\log p$ from $x$ using any ML model. Take residuals $\tilde p$.
3. Regress $\tilde q$ on $\tilde p$. The slope is $\hat\varepsilon$. Use cross-fitting to avoid own-sample bias.

```python
from doubleml import DoubleMLPLR, DoubleMLData
from sklearn.ensemble import GradientBoostingRegressor

dml_data = DoubleMLData(df, y_col='log_q', d_cols='log_p',
                        x_cols=controls)
dml = DoubleMLPLR(dml_data,
                  ml_l=GradientBoostingRegressor(),  # E[Y|X]
                  ml_m=GradientBoostingRegressor(),  # E[D|X]
                  n_folds=5)
dml.fit()
print(dml.coef, dml.se)
```

**When DML earns its keep at RetailCo.** When the firm prices off a rich, *observable* feature set — inventory levels, day of week, promo calendar, competitor scrapes, channel mix, prior-week demand, customer-segment composition — and you believe that the residual price variation after controlling for all of that is essentially noise. Pricing teams that use a documented rules engine fall into this category surprisingly often. The pricing function is a *function of features you have*. In that world, DML controls for the right things flexibly, gets honest standard errors via cross-fitting, and is straightforwardly correct.

**When DML lies to you.** When the firm's pricing function depends on anything you don't observe — manager intuition, predicted competitor moves, a separate demand forecast feeding the price engine — the unobserved part contaminates $v$, and your residual-on-residual regression is still confounded. DML does not fix unobserved confounding. It cannot. The flexibility of the ML stages only buys you better control for *what you measured*. If the pricing analyst at RetailCo runs sales through a hand-tuned model and overlays a "manager judgment" multiplier, that multiplier is the confounder, and DML cannot see it.[^1]

The honest practitioner test: can you explain the firm's pricing function to a colleague using only features in your dataset? If yes, DML is plausible. If you mumble something about "the team also looks at...", DML is washing its hands of the actual identification problem.

## Method 3: Bounds / partial identification

Manski's argument (1990 and onward) is that when point identification fails, you should not pretend otherwise — you should report the *set* of elasticities consistent with the data and a few weak assumptions. The typical practitioner reaction is "that's nice, but my manager wants a number." Both things can be true.

The simplest pricing-relevant bound assumes only **monotone treatment response** (raising price weakly does not raise quantity) and **monotone treatment selection** (the firm did not systematically price low when demand was high in a way that reverses the sign). Under those, you get bounds on $\varepsilon$ that are typically wide but truthful.

```python
# Crude monotone bound sketch
import numpy as np

# observed worst-case slope: cheapest-price avg q vs. most-expensive avg q
p_low, p_high = df.price.quantile([0.1, 0.9])
q_at_low  = df.loc[df.price <= p_low,  'q'].mean()
q_at_high = df.loc[df.price >= p_high, 'q'].mean()

# Naive arc elasticity (lower bound on |eps| under MTR+MTS):
eps_lower = (np.log(q_at_high) - np.log(q_at_low)) / \
            (np.log(p_high)    - np.log(p_low))
# Upper bound requires an extra assumption (e.g. bounded confounder strength).
```

Stoyanov et al. (2025) push this further by letting the analyst encode *managerial beliefs* about the sign and rough magnitude of selection bias — the manager who set the prices usually has a view on whether they were marking down weak demand or up strong demand. Those beliefs translate to constraints on the bias term, which translate to tighter bounds. It is a clean way to bring the pricing team's knowledge into the analysis without pretending it is data.

Bounds are honest. They are also politically hard: "I cannot give you a point estimate, but the data is consistent with elasticities between $-0.6$ and $-2.1$" is a true statement that gets you re-staffed. You will need to pair this with a decision-theoretic framing (→ Ch. 11) so that the bounds *do* recommend an action — usually a smaller price move than the point estimate would suggest, and a request for experimentation to tighten them.

## Method 4: Copula-based endogeneity correction (with a warning label)

Park and Gupta (2012) showed that if you parameterize the joint distribution of price and the demand error term $u$ with a copula, and the marginal distribution of price is *non-normal*, you can identify $\varepsilon$ without an instrument. Marketing has adopted this enthusiastically because instruments are scarce there too.

The shape of the trick is real. The problem is that it relies on a distributional assumption that is essentially uncheckable on the relevant dimension — you cannot test the joint dependence between price and an *unobserved* error, you can only assume a copula family and hope. When the copula is misspecified, the bias does not go to zero and is not even bounded in any practical sense. Recent simulation work suggests the method is fragile to mild departures from its assumptions.

My practitioner take: use it as a robustness check against DML or bounds, never as the headline number. If DML gives you $-1.4$, bounds put $\varepsilon \in [-2.0, -0.8]$, and Park-Gupta gives $-1.3$, fine, you have triangulation. If Park-Gupta is the *only* method that gives you a clean number, that clean number is an artifact of the copula assumption, not a discovery about demand.

Copulas are the most common method I see in industry decks where the modeler does not appear to have read the original paper's caveats. Read the original paper's caveats.

## Method 5: Shift-share and synthetic instruments (very brief)

Sometimes you can manufacture exogenous variation by combining a cross-sectional exposure with an aggregate shock — e.g., SKU-level cost exposure to a commodity, interacted with the global price of that commodity. Goldsmith-Pinkham et al. (2020) is the modern reference; the assumptions are subtler than they look. We treat shift-share properly in Ch. 5 in the context of demand systems. If you find yourself reaching for it now, skip ahead.

## What goes wrong

A consolidated list of the most common ways each method fails in production:

- **DML with too few controls or the wrong controls.** The flexibility is in the function class, not in the data. ML cannot impute features you didn't collect. If the pricing team uses a forecast you don't have, your DML estimate is just OLS with extra steps.
- **DML overfitting under heavy regularization or sparse data.** Cross-fitting helps; very small SKU panels still fail. Rule of thumb: be nervous below ~5000 observations per estimated parameter.
- **Copula misspecification.** Especially dangerous because the method produces tight, confident-looking standard errors even when wrong.
- **Bounds too wide to act on.** Often the right answer is "the bounds are wide; we need an experiment" (→ Ch. 2). That *is* the finding. Do not narrow bounds by adding assumptions you cannot defend.
- **Kink designs with bunching that itself responds to demand.** If customers manipulate around a free-shipping threshold in ways correlated with their underlying preference for the item, the kink stops being clean. Bunching tests are the diagnostic.
- **All methods, extrapolation.** Whatever local thing you identified, it is local. The 10% cut your category manager is considering may be outside the support of the data.

## Worked example: RetailCo headphones and the free-shipping kink

Back to the headphones. There is no experiment, but RetailCo has a $50 free-shipping threshold. Many of these SKUs sit between $35 and $65, so a non-trivial share of orders straddle the threshold, often by adding a low-cost accessory to clear $50.

This gives us a clean kink. Below $50 cart value, the marginal "effective price" of the next dollar of merchandise is $1 + \text{shipping share}$; above $50, it is $1. Pool all orders that contain a headphone SKU, look at the density and the average order quantity as a function of pre-shipping cart value. We see:

1. A spike at $50 (bunching) — customers actively crossing the threshold.
2. A jump in attach-rate above $50 — the accessory effect.
3. Within-headphone-SKU quantity above vs. below $50 controlling for SKU, week, channel.

A reasonable identification claim: among orders near the kink, the marginal effective price of the headphone is *locally* exogenous to demand for the headphone, because the threshold is fixed company policy and the customer's tendency to bunch is a function of cart composition, not of headphone demand specifically. Estimate the elasticity on this local sample. Get something like $\hat\varepsilon \approx -1.6$ with a reasonable confidence interval.

Now run DML on the full panel with all the controls (inventory, promo calendar, competitor prices, week, channel). You get $\hat\varepsilon_{DML} \approx -1.1$. Run Manski bounds: $\varepsilon \in [-2.4, -0.5]$.

What do you report? All three, with the kink estimate as the headline because it has the cleanest identification, DML as a sanity check (the gap from $-1.6$ to $-1.1$ is itself informative — likely some residual confounding the DML didn't catch), and bounds as the honest uncertainty envelope. Recommend a small price test (→ Ch. 2) to tighten further. The category manager gets a number, but they get the right number of footnotes attached to it.

## When to fold

Sometimes there is no kink, the controls are thin, and you have to write the memo that says: *we cannot estimate this elasticity from the data we have. The methods that pretend to (copula, naive OLS, ML-without-identification) will produce numbers, but those numbers will be wrong in directions we cannot sign.* The memo should not stop there. It should propose the cheapest experiment that *would* identify it — a coupon test, a geo test, a randomly-timed price change on a subset of SKUs — and estimate its cost, duration, and expected statistical precision (→ Ch. 2).

This is the highest-leverage thing a pricing data scientist does, and it is uncomfortable, because it looks like you are refusing to do the work. You are not. You are refusing to fabricate identification. The output of the memo is a budget request for an experiment, which is what should have existed from the start.[^2]

## Key references

- [Chernozhukov, V. et al. (2018). Double/Debiased Machine Learning for Treatment and Structural Parameters. Econometrics Journal.](https://academic.oup.com/ectj/article/21/1/C1/5056401) — Foundational paper. Worth one careful read.
- [DoubleML Python package documentation.](https://docs.doubleml.org/stable/index.html) — Production-quality implementation, with sensible defaults.
- [Park, S. & Gupta, S. (2012). Handling Endogenous Regressors by Joint Estimation Using Copulas. Marketing Science.](https://pubsonline.informs.org/doi/10.1287/mksc.1120.0718) — Read it for the math; read the simulations elsewhere for the caveats.
- [Manski, C. (2003). Partial Identification of Probability Distributions. Springer.](https://link.springer.com/book/10.1007/b97478) — The bounds-not-points worldview, in book form.
- [Stoyanov, A. et al. (2025). Partial Identification of Demand Elasticities with Managerial Beliefs.](https://doi.org/) — Recent extension of Manski bounds using elicited prior beliefs from pricing managers.
- [Dalton, C. (2014). Estimating Demand with Nonlinear Pricing.](https://doi.org/) — Kinks as identification, with retail-relevant examples.
- [Goldsmith-Pinkham, P., Sorkin, I., Swift, H. (2020). Bartik Instruments: What, When, Why, and How. AER.](https://www.aeaweb.org/articles?id=10.1257/aer.20181047) — Shift-share IV done carefully.

[^1]: A common dodge: "we'll just throw the manager judgment multiplier into $x$ if we can scrape it." Sometimes possible. But if the multiplier is itself a function of the manager's *forecast* of demand, you are now conditioning on a post-treatment variable from the pricing team's perspective and collider-biasing yourself. The careful version of this is to model the pricing function explicitly, which is what structural demand estimation (→ Ch. 5) actually does.

[^2]: I once saw a 90-page deck estimating elasticity from observational data with seven different methods, every one of which gave a different sign for one of the SKUs. The right output of the project was a one-page experiment proposal. We eventually wrote it. The intervening six months were not the fault of the methods.

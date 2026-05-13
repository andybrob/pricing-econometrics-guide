# 1. The Pricing Problem — Why Generic Causal Inference Isn't Enough

## The job you've been handed

Someone at RetailCo asks: "if we cut the price of this SKU by 10%, what happens to revenue?" You pull the last two years of sales, fit a regression of log quantity on log price, and read off the coefficient. You report an elasticity of $-0.4$ — fairly inelastic, suggesting a price cut would lose money. Pricing team thanks you, raises the price 5%, sales collapse, and the post-mortem lands on your desk.

This chapter is about why the regression was always going to give you the wrong answer, and why pricing — uniquely among the questions a data scientist gets asked — needs its own toolkit. Generic causal inference helps. It is not enough.

## What's different about pricing

Three things break the standard regression in ways that don't usually show up in, say, "did this email campaign work."

### 1. Simultaneity (Working 1927)

Prices and quantities are jointly determined. The firm sets prices in response to expected demand; consumers respond to those prices. When you regress observed quantity on observed price, you're tracing out neither a demand curve nor a supply curve — you're tracing out the locus of *equilibria*, which depends on whatever shocks are moving demand and supply around. Elwood Working pointed this out in 1927.[^1] A century later, papers still get published with people regressing sales on price and calling it elasticity.

In RetailCo terms: the manager who marked down the electronics SKU last spring did it because inventory was piling up — i.e., because demand was already soft. The "price drop caused demand recovery" story you'll read from naive OLS is partly the price effect and partly the manager's information about future demand bleeding into the assignment of price.

### 2. Selection in historical price variation

The prices you see in the data aren't a random sample of the prices the firm *could* have charged. They are the prices the firm *chose to charge*, given everything it knew. That information set includes things you cannot observe (competitor moves, the buyer's predicted intent score, weather forecasts, a manager's hunch). Every unobserved demand shifter that the pricing team responded to is a confounder, and unlike in many causal inference problems, the confounding is *adversarial*: the firm's whole job is to set price as a function of demand.

This is why the natural experiments that work elsewhere — "we A/B tested two website versions" — are so much harder here. The firm hardly ever wants to *not* respond to its own information.

### 3. Equilibrium and extrapolation

Even if you nailed the elasticity at today's price, it is a *local* object. Demand curves bend. Competitors react. Reference price effects mean that a 10% cut today changes what consumers will pay tomorrow. You are estimating a derivative at a point, but the question you've been asked ("what happens at this new price?") is about a different point on the curve, possibly with the curve itself shifting.

The standard causal inference toolbox — propensity scores, DiD, matching — gives you a way to think about *whether the comparison is fair*. It mostly doesn't help with extrapolation, doesn't model the equilibrium response, and doesn't help when both sides of the market are moving in response to each other.

## Why this matters for method choice

These three problems map cleanly onto the rest of the book:

- **Simultaneity** is what instrumental variables (→ Ch. 2, 4) and structural demand models (→ Ch. 5) exist to solve. If you cannot find an exogenous mover of price, you cannot identify elasticity from observational data, full stop.
- **Selection in historical pricing** is the gap that ML-based identification strategies (→ Ch. 3) and experiment-as-instrument designs (→ Ch. 2) attempt to close. The honest answer to "estimate elasticity from sales data without any source of exogenous variation" is: you can't, no matter how flexible your model.
- **Equilibrium / extrapolation** is why we eventually need decision-theoretic framing (→ Ch. 11) rather than point estimates, and why backtesting (→ Ch. 12) has to treat production prices as a continuously updating data-generating process rather than ground truth.

## A small piece of math

If you remember nothing else, remember this. The structural demand equation is

$$ \log q = \alpha + \varepsilon \log p + \beta' x + u, $$

where $u$ contains everything that shifts demand and isn't in $x$. Price $p$ is endogenous if $\text{Cov}(\log p, u) \neq 0$ — i.e., if whoever set $p$ knew anything about $u$. In any firm running a pricing function, this covariance is essentially never zero.

OLS gives you

$$ \hat{\varepsilon}_{OLS} = \varepsilon + \frac{\text{Cov}(\log p, u)}{\text{Var}(\log p)}. $$

The second term is the bias. Whether it inflates or attenuates $\varepsilon$ depends on whether the firm raises prices in response to positive demand shocks (likely — bias toward zero, demand looks "less elastic" than it is) or whether the firm cuts prices in response to negative demand shocks (clearance — bias away from zero, demand looks "more elastic" than it is). At RetailCo it is usually a mix, and the mix changes by category, which is why a naive cross-category model is doing something almost worse than nothing.

## The high-ROI moves, ranked

Practitioner reality, not textbook:

1. **Run a price experiment if you can, even a small one.** A single randomized coupon campaign is worth more than a year of clever observational modeling. We talk about this in Ch. 2.
2. **If you can't experiment, find structural variation in price that the firm did not choose.** Cost shocks, tax changes, supplier-driven moves, nonlinear price schedules. These become your instruments (→ Ch. 4, 5).
3. **If you have none of the above, stop trying to estimate "the" elasticity.** Report bounds (→ Ch. 3), use set identification, or say "I don't know" and lobby for an experiment. Confident point estimates from confounded data are how careers end.
4. **Once you have an estimate, never use it directly for pricing.** Wrap it in a decision framework with uncertainty (→ Ch. 11). The cost of being wrong is asymmetric — a price set too high loses revenue at a known rate; a price set too low can be hard to unwind because of reference-price effects.

## What this guide is not

We do not cover:
- Auction theory and ad pricing (specialized, different machinery)
- Macro-level pass-through (firms-to-consumer aggregated)
- Game theory of repeated competition (some hints in Ch. 9, but not core)

We do cover most of what a working pricing data scientist needs in retail, subscriptions, marketplaces, and B2B with negotiated discounts.

## Key references

- [Working, E. (1927). What do statistical "demand curves" show? QJE.](https://academic.oup.com/qje/article-abstract/41/2/212/1837858) — The original simultaneity argument. Worth reading once in your life.
- [Berry, S., Levinsohn, J., Pakes, A. (1995). Automobile prices in market equilibrium. Econometrica.](https://www.jstor.org/stable/2171802) — The structural workhorse. We return to BLP in Ch. 5.
- [Athey, S., Imbens, G. (2019). Machine learning methods that economists should know about. Annual Review of Economics.](https://www.annualreviews.org/doi/10.1146/annurev-economics-080217-053433) — The bridge between ML and causal inference, much of which is directly applicable to pricing.
- [Chernozhukov, V., et al. (2018). Double/debiased machine learning. Econometrics Journal.](https://academic.oup.com/ectj/article/21/1/C1/5056401) — The foundation of most modern observational pricing methods (→ Ch. 3).

[^1]: Working actually framed it more carefully than most modern presentations: the question was whether you could ever recover *anything* useful from market data on prices and quantities, and his answer was "only if you have variation that shifts one curve but not the other." That insight is the entire content of instrumental variables, decades before the term existed.

# 9. Cross-Price Effects, Cannibalization, and Portfolio Pricing

## The job you've been handed

Black Friday is six weeks out. The TV buyer at RetailCo wants to mark down the 55" mid-tier model by $200 to anchor the doorbuster ad. She wants to know two things: (1) how much of the lift comes from people who would otherwise have bought one of our other seven TV models, and (2) how much comes from people who would otherwise have bought a competitor's TV — or no TV at all. The first number is cannibalized revenue she's already going to book. The second is incremental.

A few weeks ago you handed her an own-price elasticity for that SKU. She is no longer impressed. She wants the *off-diagonal* entries of an $8 \times 8$ matrix, and she wants a defensible answer about what happens to category revenue, not just the one SKU.

This chapter is about that matrix — where it comes from, why most published versions of it are wrong, and how to do something useful with it once you have one.

## The core idea

For a catalog of $J$ products with prices $p = (p_1, \ldots, p_J)$ and quantities $q = (q_1, \ldots, q_J)$, the full elasticity object is the matrix

$$ \varepsilon_{jk} = \frac{\partial \log q_j}{\partial \log p_k}. $$

The diagonal is the familiar own-price elasticity, $\varepsilon_{jj} < 0$ for a normal good. The off-diagonals are cross-elasticities: $\varepsilon_{jk} > 0$ means $k$ is a substitute for $j$ (raising $k$'s price drives demand to $j$), and $\varepsilon_{jk} < 0$ means $k$ is a complement (think razor and razor blades, console and games). In a retail TV catalog almost every off-diagonal is positive — the products substitute for each other — and the interesting question is *how much*.

The elasticity matrix is mathematically clean and almost unusable in stakeholder conversations. Diversion ratios are the practitioner-friendly transformation. Define

$$ D_{j \to k} = \frac{-\partial q_k / \partial p_j}{\partial q_j / \partial p_j}, $$

read as: "of the customers who walk away when $j$'s price rises, what fraction goes to $k$?" The diversion ratio from $j$ to the outside option ("they don't buy a TV from us at all") is $1 - \sum_{k \neq j} D_{j \to k}$. Antitrust authorities have been using diversion for thirty years (the U.S. Merger Guidelines run on it) precisely because it converts a derivative into a probability, and probabilities can be argued about by people who never took linear algebra.

For RetailCo's TV problem, the answer the buyer actually wants is the row $D_{55\text{TV} \to k}$ for $k$ ranging over the other seven TVs plus an "outside option" that captures both competitor purchases and no-purchase. That is the cannibalization story in one row.

## Where the matrix comes from

Three honest routes, ranked by the data you have.

**Route 1: structural model.** If you fit a discrete-choice demand system (→ Ch. 5), the elasticity matrix falls out of the estimated utility parameters. PyBLP computes it for you. For a mixed-logit specification, the cross-elasticity is

$$ \varepsilon_{jk} = -\frac{p_k}{s_j} \int \alpha_i\, s_{ij}\, s_{ik}\, dF(\alpha_i), $$

where $s_{ij}$ is the choice probability for consumer $i$ on product $j$ and $\alpha_i$ is their price sensitivity. The integral encodes substitution: products that share customers with similar $\alpha_i$ values (high-end SKUs cluster on low-$\alpha_i$ buyers) substitute more for each other than IIA would suggest. This is the BLP machinery (→ Ch. 5) doing exactly what it was designed to do.

**Route 2: experimental variation, SKU by SKU.** If RetailCo has run randomized price tests on individual SKUs, you can read cross-effects directly off the data: when you drop the price on SKU 3, what happens to sales of SKUs 1, 2, 4–8? This is the highest-credibility route per cell, but $J(J-1)$ cells of experiments is rarely a budget anyone signs off on. In practice you have experiments on a handful of cells and have to extrapolate.

**Route 3: reduced-form regression with shrinkage.** Run a panel regression of $\log q_{jt}$ on $\log p_{1t}, \ldots, \log p_{Jt}$ plus fixed effects and whatever controls you have, with shrinkage on the cross-price coefficients. This is what most practitioners do, what most published "elasticity matrix" reports are, and almost always trash without serious regularization. We will return to this; it is the section where the high-ROI lives.

Whichever route you take, *the cross-elasticity matrix from observational data is usually trash* unless you have either a credible structural model or aggressive shrinkage. The off-diagonal entries are small numbers estimated off correlations in prices that the firm itself was setting. There are $J^2$ of them. The signal-to-noise on any individual entry is brutal, the simultaneity problem from Ch. 1 lives in every cell, and the published matrices you'll see in vendor decks are mostly noise dressed up as signal. Treat with appropriate suspicion.

## Hierarchical Bayesian shrinkage — the single most underutilized method in this book

Take this seriously. If you remember one technique from this chapter, make it this one.

The pricing team has 230 audio SKUs and three years of weekly sales. Some SKUs sell 500 units a week, some sell 5. Asking the data to tell you 230 own-elasticities and $230 \times 229$ cross-elasticities directly is asking it to fit roughly 53,000 parameters on data that has the rank of maybe a few thousand. The reduced-form regression will report numbers. They will be noise.

The Rossi-Allenby-McCulloch (2005) framework is the right answer and has been for twenty years. Model elasticities hierarchically: each SKU $j$ has its own own-elasticity $\varepsilon_{jj}$ and cross-elasticities $\varepsilon_{jk}$, drawn from a category-level distribution:

$$ \varepsilon_{jj} \sim \mathcal{N}(\mu_{c(j)}, \tau_c^2), \quad \varepsilon_{jk} \sim \mathcal{N}(\mu_{c(j), c(k)}, \tau_{cc}^2), $$

where $c(j)$ is the category (or nest, or shelf) that SKU $j$ belongs to. The category-level means and variances $(\mu, \tau)$ are themselves estimated from the data — partial pooling. SKUs with thick data get estimates close to their own MLE; SKUs with thin data get pulled toward the category mean. The shrinkage strength is *learned* from how variable elasticities actually are within the category.

The practitioner payoff is enormous. The new fourth-quarter SKU with three weeks of data is no longer a useless estimate — it inherits the category prior. The cross-elasticity between two SKUs that rarely had simultaneous price variation is no longer noise — it is shrunk toward the category-pair mean. The matrix as a whole satisfies sensible aggregate properties because the hierarchy enforces them.

The implementation, in 2026, is a half-day of work. `numpyro`, `pymc`, or `cmdstanpy` will fit a hierarchy over a few hundred SKUs in tens of minutes. The vendor tools and DIY OLS-with-FEs setups that most retailers actually use give you nothing comparable. Hierarchical Bayesian shrinkage is the single most underutilized high-ROI method in retail pricing, and the gap between what state-of-the-art looks like in academic papers and what a typical pricing team is doing in 2026 is somewhere between embarrassing and a career opportunity. Take it.

## Empirical Bayes when full Bayes is too expensive

Full hierarchical Bayes wants an MCMC sampler. For 10,000 SKUs across 50 categories, that becomes painful. Empirical Bayes is the pragmatic shortcut.

The recipe: estimate per-SKU elasticities with OLS or IV (route 3 above, no shrinkage), then *learn the shrinkage parameters from the cross-sectional distribution of those estimates*. The category mean $\hat\mu_c$ is the average of $\hat\varepsilon_{jj}$ over SKUs in category $c$; the shrinkage variance $\hat\tau_c^2$ is estimated from the spread of those raw estimates minus the average sampling variance (so the prior captures genuine SKU-to-SKU variation, not estimation noise). The James-Stein shrinkage weight for SKU $j$ is then

$$ w_j = \frac{\hat\tau_c^2}{\hat\tau_c^2 + \widehat{\text{Var}}(\hat\varepsilon_{jj})}, \quad \tilde\varepsilon_{jj} = w_j \hat\varepsilon_{jj} + (1 - w_j) \hat\mu_c. $$

SKUs with precise raw estimates ($w_j \approx 1$) barely shrink; SKUs with noisy raw estimates ($w_j \approx 0$) collapse onto the category prior. Apply the same logic to cross-elasticities, grouped by category-pair. This is the EB approximation to the Rossi-Allenby-McCulloch model and gets you most of the way at a fraction of the compute.

In practice: fit EB first, use it as the working matrix while you wait for the full Bayes job to finish, and verify the full posterior agrees on the entries you actually care about for the upcoming decision.

## Bundling

Bundling is the corner of portfolio pricing where theory is older, prettier, and slightly less useful than practitioners want. The Adams-Yellen (1976) framework laid out when pure bundling, mixed bundling, and component pricing each dominate, as a function of how consumer valuations covary across the bundled goods. The basic result: bundling is profitable when valuations are *negatively correlated* across the products, because the bundle averages out variation in willingness to pay and lets the seller capture more of the demand curve with one price. Bakos-Brynjolfsson (1999) extended this to large information-goods bundles where the law of large numbers makes valuations effectively deterministic at the bundle level — the canonical defense of Microsoft Office and Netflix.

For RetailCo, the practical bundling moves are narrower than the theory. A TV-plus-soundbar bundle, a console-plus-controller-plus-game bundle, a starter-kit assemblage for a new buyer. The pricing question is concrete: given own-elasticities for the constituents and the cross-elasticities among them (which we now have, from the matrix), what's the right bundle price?

The mechanics: write down expected revenue from the bundle at price $p_B$, minus expected revenue lost from substitution out of standalone sales of the constituents. Optimize over $p_B$. The cross-elasticities tell you the substitution-out term. Without them, every retailer that prices a bundle is guessing — and most are guessing low, leaving margin on the table because the cannibalization fear is louder than the cross-sell math.

The recent ML angle: learning *which* bundles to offer in the first place, from transaction co-occurrence and embedding-based similarity. This is a recommender-systems problem dressed in pricing clothes. Treat it as such — the bundle composition decision and the bundle price decision are separable in practice, and the latter is where the elasticity matrix earns its keep.

## Portfolio optimization — the math is not as scary as it looks

Given the elasticity matrix $\varepsilon$ and marginal costs $c$, the profit-maximizing price vector $p^*$ solves a system of first-order conditions. For a single multi-product firm with no constraints, the textbook condition is

$$ p_j - c_j = -\sum_k \frac{s_k}{s_j} \cdot (\varepsilon^{-1})_{kj} \cdot p_k, $$

i.e., the optimal markup on $j$ depends on the *inverse* of the demand-side substitution matrix, weighted by current shares. That inversion is what links pricing on one product to pricing on every other. In a portfolio with strong substitution, the right move on a cannibal-prone SKU is often *not* to chase short-run revenue on it — the inverse-matrix term penalizes you for stealing from your own complementary products.

Most practitioners skip portfolio optimization because the inverse matrix looks scary and the FOC is unfamiliar. The lift is real, and the implementation is one screen of cvxpy:

```python
import cvxpy as cp
import numpy as np

# eps:        J x J cross-elasticity matrix at current prices
# p_curr:     J vector of current prices
# q_curr:     J vector of current quantities
# c:          J vector of marginal costs
# Local linear approximation: log q = log q_curr + eps @ (log p - log p_curr)

log_p = cp.Variable(J)
log_q = np.log(q_curr) + eps @ (log_p - np.log(p_curr))
revenue = cp.sum(cp.multiply(cp.exp(log_p), cp.exp(log_q)))
cost = cp.sum(cp.multiply(c, cp.exp(log_q)))
profit = revenue - cost

constraints = [
    log_p >= np.log(c * 1.05),                      # floor: 5% above marginal cost
    log_p <= np.log(p_curr * 1.20),                 # ceiling: don't move more than 20%
    cp.abs(log_p - np.log(p_curr)) <= 0.10,         # trust-region around current prices
]

cp.Problem(cp.Maximize(profit), constraints).solve()
p_star = np.exp(log_p.value)
```

This is intentionally a *local* optimization around current prices, because the elasticity matrix is itself a local object and extrapolating it to a new price vector that's far away violates the assumption it was estimated under. Re-fit the matrix at the new prices and iterate. Bertsimas and colleagues have a line of work on robust portfolio pricing under elasticity uncertainty (Bertsimas-Sturt 2020 and follow-ups) that wraps this in an uncertainty set — the right way to do this in production, especially when the elasticity matrix has fat posterior tails.

A few-product portfolio, optimized properly, will typically reveal that the textbook-independent prices are leaving 2–8% of category profit on the table. On a category that does $50M a year, that is real money. The math is one paragraph of linear algebra. Most pricing teams have never run it.

## The Amazon problem

When RetailCo's catalog hits $J = 10{,}000$ SKUs, the full $N \times N$ matrix has $10^8$ entries. You will not estimate that. You will not store it as a dense matrix in production. You need structure.

Three structural moves, used in combination:

**Low-rank approximation.** Most cross-elasticity matrices in retail are approximately low-rank: substitution is driven by a small number of latent factors (price tier, category, brand, occasion). Factorize $\varepsilon = U \Lambda V^\top$ with $U, V \in \mathbb{R}^{J \times r}$ for some $r \ll J$. Estimate $U, V, \Lambda$ directly from the data with regularization. Storage drops from $J^2$ to $2Jr$, and the implicit smoothing acts as regularization in its own right.

**Category-level structure.** Restrict cross-elasticities to be nonzero only within category, and within category use a block-structured model (or a hierarchical Bayes prior that effectively does the same). This is the "BLP with nests" move (→ Ch. 5), applied at scale. Almost all the substitution mass is within category in any case; the assumption is mild and the scale benefit is enormous.

**Embedding-based substitution.** Learn a product embedding from co-view and co-purchase data — the same embedding the recommender team already has. Distance in embedding space proxies for substitutability; the cross-elasticity model is then a parameterized function of embedding distance plus a few learned scaling parameters. This is what the modern marketplace-scale pricing systems actually run, and the embeddings are usually somebody else's problem.

Pick a combination based on catalog scale: at $10^3$ SKUs, hierarchical Bayes alone is fine. At $10^4$, add low-rank or category structure. At $10^5$+, embedding-based substitution is the only thing that scales.

## What goes wrong

**Unstable estimates.** Cross-elasticities are small numbers, often within an order of magnitude of zero, estimated off limited price variation. A 30% change in the estimate from refitting on a different subset is normal. Bootstrap the matrix and report uncertainty on the *decision* (the optimal price vector, the diversion row for the SKU in question), not on individual cells.

**Sign violations.** Theory says cross-elasticities between substitutes should be positive. The estimated matrix will have negative entries. Some are real (genuine complementarity that surprised you), most are noise. Sign-restrict in your prior, or zero out small-magnitude entries below a threshold and inspect the surviving negatives one by one.

**Diversion ratios that don't sum sensibly.** The diversion ratios out of $j$ should sum to a number in $[0, 1]$ — the rest goes to the outside option. If they sum to 1.3 or to $-0.2$, your matrix is internally inconsistent. This is a basic sanity check that vendor-built systems routinely fail. Run it.

**Shelf-adjacency check.** Items that sit next to each other on the website or shelf, or that show up together in search results, should substitute more than items that don't. If your matrix says the 65" OLED substitutes more for an apparel SKU than for the 55" OLED next to it, something is wrong. Cross-reference the matrix against the merchandising team's domain knowledge before publishing. They will catch the obvious errors faster than your held-out RMSE will.

**Extrapolating the matrix far from current prices.** Elasticities are local. A matrix estimated at current prices will be wrong, sometimes badly wrong, at prices 30% away. Limit price moves to a trust region; re-estimate after each round of price changes.

## Worked example: RetailCo's TV catalog

Setup: 8 TV SKUs at current prices ranging $400 to $2,200, all in the 50-65" range, mix of LED and OLED. Eighteen months of weekly sales by region. BLP fit from Chapter 5 gives the $8 \times 8$ elasticity matrix. The buyer wants to cut SKU 4 (the 55" mid-tier OLED, current price $1,200) to $1,000 — a 17% drop.

```python
import numpy as np
import pyblp

# Assume `results` is a fitted pyblp Problem.solve() output from Ch. 5.
# Elasticities computed at the market level then averaged for a portfolio summary.
elasticities = results.compute_elasticities()        # shape (markets, J, J)
eps = elasticities.mean(axis=0)                      # shape (J, J)
own_eps = np.diag(eps)                               # (J,)

# Diversion ratio from j to k: -dq_k/dp_j / (dq_j/dp_j)
# dq_j/dp_j = eps[j,j] * q_j / p_j  ;  dq_k/dp_j = eps[k,j] * q_k / p_j
# So D_{j -> k} = -(eps[k,j] * q_k) / (eps[j,j] * q_j)
q = q_curr                                           # (J,)
diversion = -(eps.T * q[None, :]) / (np.diag(eps) * q)[:, None]
np.fill_diagonal(diversion, 0.0)
outside_share = 1.0 - diversion.sum(axis=1)          # to no-purchase / competitor

# Row 4 is what the buyer asked for: where does SKU 4 demand come from when we cut it?
# (Equivalently, where would it go if we raised the price.)
print('Diversion out of SKU 4:', dict(zip(sku_names, diversion[4])))
print('Outside option:', outside_share[4])
```

Suppose the diversion row comes out (rounded):

| To SKU | 55" entry-LED | 55" mid-LED | 55" prem-LED | 55" mid-OLED (cut) | 55" prem-OLED | 65" mid-LED | 65" prem-OLED | 75" prem-OLED | Outside |
|---|---|---|---|---|---|---|---|---|---|
| $D_{4 \to k}$ | 0.04 | 0.09 | 0.11 | — | 0.18 | 0.07 | 0.13 | 0.05 | 0.33 |

Reading: of marginal buyers attracted by the $200 cut on SKU 4, 33% are incremental (came from outside — competitor or no-purchase), and 67% are cannibalized from the other seven TVs. The biggest single cannibalization target is the 55" premium OLED (18%), which is the next SKU up. The 65" premium OLED loses 13% — buyers trading down a size to get the OLED at the lower price point. Outside option of 33% is plausible for a mid-tier mainstream SKU on Black Friday, when competitor cross-shopping is at its peak; would be lower at 15-20% in a normal week.

The category revenue impact: incremental units times margin on SKU 4, minus cannibalized units times the *foregone* margin on whatever SKU they would have bought instead. Run the cvxpy block above with SKU 4's price fixed at $1,000 to find the optimal repricing of the rest of the catalog conditional on the doorbuster. Usually the optimal portfolio response is to *raise* the prices of the two SKUs that are most cannibalized (the 55" and 65" premium OLEDs), partially offsetting the lost margin from buyers who would have shopped up. This is the kind of move pricing teams almost never make, because nobody told them the matrix said to.

Validation (→ Ch. 12): hold out one region, re-fit, recompute the diversion row, check that the top three cannibalization targets are the same. If a held-out fit reorders the diversion row meaningfully, your matrix is overfit and your portfolio recommendation is on sand. Sign-check every entry. Show the diversion table to the merchandising team and ask which entries surprise them; defend or revise.

## Practitioner advice, compressed

1. Diversion ratios, not raw cross-elasticities, in any conversation with non-quants. They convert linear algebra into probability and they're how antitrust authorities have argued these questions for thirty years.
2. The cross-elasticity matrix from raw observational data is trash. Either model it structurally (→ Ch. 5) or shrink it hierarchically.
3. Hierarchical Bayesian shrinkage à la Rossi-Allenby-McCulloch is the highest-ROI move in this entire chapter. Half a day in `numpyro` or `pymc`, and you go from "noise" to "production-grade portfolio matrix."
4. Run the portfolio optimization. The math is one cvxpy block. Most pricing teams have never done it and are leaving 2–8% of category profit on the table.
5. At Amazon scale, low-rank + category + embeddings. Pure $N \times N$ never exists in production.
6. Validate against shelf adjacency and merch-team intuition before validating against held-out RMSE. Domain priors catch the worst errors fastest.

## Key references

- [Adams, W. J., Yellen, J. L. (1976). Commodity bundling and the burden of monopoly. QJE.](https://academic.oup.com/qje/article-abstract/90/3/475/1873020) — The founding bundling paper.
- [Bakos, Y., Brynjolfsson, E. (1999). Bundling information goods. Management Science.](https://pubsonline.informs.org/doi/10.1287/mnsc.45.12.1613) — Large bundles and the law-of-large-numbers argument.
- [Rossi, P., Allenby, G., McCulloch, R. (2005). Bayesian Statistics and Marketing. Wiley.](https://onlinelibrary.wiley.com/doi/book/10.1002/0470863692) — The bible for hierarchical Bayes in marketing/pricing. Mandatory.
- [Conlon, C., Mortimer, J. (2021). Empirical properties of diversion ratios. RAND J. Econ.](https://onlinelibrary.wiley.com/doi/10.1111/1756-2171.12379) — Diversion as the practitioner-facing transformation of cross-elasticities.
- [Bertsimas, D., Sturt, B. (2020). Computation of exact bootstrap confidence intervals: complexity and deterministic algorithms. Operations Research.](https://pubsonline.informs.org/journal/opre) — Robust portfolio optimization under elasticity uncertainty.
- [Gabel, S., Timoshenko, A. (2022). Product choice with large assortments: a scalable deep-learning model. Management Science.](https://pubsonline.informs.org/doi/10.1287/mnsc.2021.4255) — Embedding-based substitution at marketplace scale.
- [PyBLP documentation — computing elasticities.](https://pyblp.readthedocs.io/en/stable/_api/pyblp.ProblemResults.compute_elasticities.html) — The library call.

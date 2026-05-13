# 5. Demand Systems at Scale (BLP, PyBLP, and Modern Extensions)

## The job you've been handed

The pricing team at RetailCo is happy with the headphone-SKU elasticity from Chapter 2. They are not happy for long. The next meeting they ask: "if we cut $15 off the SKU 47 headphones, what happens to the *rest* of the audio category?" There are 230 SKUs in audio. They share shelf space, search results, and a substantial overlap in customer consideration sets. You estimated one elasticity. They are asking for a $230 \times 230$ matrix of cross-price elasticities, and they want it by end of quarter.

A coupon experiment per cell is $52{,}900$ experiments. You will not be running those. What you need is a *model* of substitution — something that lets the data on a tractable number of moments imply the full elasticity matrix. That model is BLP, and this chapter is about why it has a cult following, why it is genuinely hard to get right, and what has changed in the last five years that makes the practitioner's life better.

## The core idea

Consumers choose one product from many. Each product $j$ has observed characteristics $x_j$ (brand, features, screen size), a price $p_j$, and an unobserved characteristic $\xi_j$ that captures things like brand image and shelf placement. A consumer $i$'s utility from $j$ in market $t$ is

$$ u_{ijt} = x_{jt}'\beta_i - \alpha_i p_{jt} + \xi_{jt} + \epsilon_{ijt}, $$

where $\epsilon_{ijt}$ is an i.i.d. Type-I extreme value shock (this is what makes the math go), and $(\alpha_i, \beta_i)$ are *consumer-specific* coefficients drawn from a distribution with parameters $\theta_2$. Consumers also have an outside option $j=0$ with utility normalized to $\epsilon_{i0t}$.

Three moves make this estimable from data you actually have.

**Move 1 (Berry 1994).** Aggregate the individual choice probabilities to predicted market shares $\hat s_{jt}(\delta_t, \theta_2)$, where $\delta_{jt} = x_{jt}'\beta - \alpha p_{jt} + \xi_{jt}$ is the *mean utility* of product $j$ in market $t$. Berry showed that the mapping $\delta_t \mapsto s_t$ is invertible: given observed shares $s_{jt}$, there is a unique $\delta_t$ that reproduces them. So you can recover $\delta_{jt}$ from data without knowing $\theta_2$ first.

**Move 2.** Once you have $\delta_{jt}$, write
$$ \delta_{jt} = x_{jt}'\beta - \alpha p_{jt} + \xi_{jt}. $$
This is a linear regression of $\delta_{jt}$ on $(x_{jt}, p_{jt})$ with the unobserved $\xi_{jt}$ as the error. Price is correlated with $\xi_{jt}$ — products with strong unobserved appeal are priced higher — so OLS biases $\alpha$ toward zero. Sound familiar (→ Ch. 1)? It's the same simultaneity problem, lifted into a discrete-choice setting. You instrument for price.

**Move 3.** Estimate the nonlinear parameters $\theta_2$ (the random-coefficient distribution) by GMM, using moment conditions that say $\xi_{jt}$ is orthogonal to your instruments. Inner loop: invert shares to get $\delta_t(\theta_2)$. Outer loop: search over $\theta_2$ to minimize the GMM objective.

That is the entire BLP machine. Two loops, one inversion, one IV. Everything in this chapter is either implementing this, fixing it when it breaks, or generalizing it.

## The logit / nested / mixed / BLP hierarchy

Each step in this hierarchy buys you flexibility at a real cost.

**Plain logit.** No random coefficients — every consumer has the same $\alpha$. Shares have a closed form, $s_{jt} = \exp(\delta_{jt}) / (1 + \sum_k \exp(\delta_{kt}))$. The Berry inversion is then literally $\delta_{jt} = \log s_{jt} - \log s_{0t}$, and BLP collapses to a *linear IV regression* of $\log s_{jt} - \log s_{0t}$ on $(x_{jt}, p_{jt})$. Beautifully easy. The cost: the *Independence of Irrelevant Alternatives* (IIA) property. A price cut on the SKU 47 headphones steals share from every other product *proportionally to its current share*. That is exactly the substitution pattern your pricing team will mock you for.

**Nested logit.** Group products into nests (in-ear vs. over-ear, say). Within a nest, substitution is stronger; across nests, weaker. One parameter per nest controls the strength. Cheap, often a huge improvement over plain logit, and still has closed-form shares. If you do nothing else in this chapter, *at least try nested logit* before you tell a stakeholder that elasticities are an IIA story.

**Mixed (random coefficients) logit without supply.** Let some coefficients vary across consumers — typically $\alpha_i$ and a few key slopes on price-sensitive features. Substitution patterns are now driven by *which characteristics consumers are heterogeneous over*: a price cut on a high-end SKU steals more from other high-end SKUs because high-$\alpha_i$ consumers cluster on cheap products. No closed form for shares; you simulate them with $R$ draws from the consumer distribution. The integration is where most production BLP setups quietly go wrong.

**Full BLP.** Add the supply side (firms set prices via a Nash-Bertrand FOC, marginal costs are functions of cost shifters) and estimate demand and supply jointly. The supply side adds moments and tightens identification, but it adds assumptions about the conduct model that may or may not match RetailCo's actual price-setting process. Most retail/marketplace applications stop at the demand-side BLP; full BLP is the standard in industrial-organization research where firm behavior is the object of interest.

For RetailCo's audio category, the right starting point is mixed logit with a random coefficient on price and on one or two characteristics that genuinely segment the market. You add nests if substitution still looks too uniform. You add the supply side only if you actually believe Nash-Bertrand is RetailCo's pricing rule, which it almost certainly is not.

## PyBLP and the practitioner's actual entry point

The honest practitioner answer to "how do I estimate BLP?" is: use PyBLP. Conlon and Gortmaker (2020) is the reference implementation, and Conlon and Gortmaker (2025) is the updated practitioner guide with the lessons of five more years of production use. Do not write your own GMM-with-inversion code unless you are very sure you know why you are not using PyBLP.

That is not a cop-out. The PyBLP authors have spent a decade fixing bugs that you would otherwise spend six months rediscovering. The defaults are not always right, but the *failure modes* are well-documented, the diagnostics are built in, and the codebase is what the rest of the field benchmarks against.

The things you should set and not leave on defaults:

**Integration.** The simulated shares depend on $R$ draws from the consumer distribution. Conlon-Gortmaker's recommendation: use modified Latin hypercube sampling or quasi-Monte-Carlo (Halton, Sobol) sequences, not pseudorandom draws, and use $R = 1000$ or more for production. Pseudorandom Monte Carlo with $R = 100$ is the default in lots of tutorials and is the single most common source of "BLP doesn't converge" complaints. The objective surface from undersimulated shares is jagged, and the optimizer dies on the noise.

**Optimization.** Use a tight tolerance on the *inner* loop (the contraction that recovers $\delta_t$). $10^{-14}$ is the right order of magnitude. Loose inner-loop tolerances bleed into the outer GMM objective and create spurious local optima. For the outer loop, BFGS or L-BFGS-B with a generous restart budget; the objective is smooth in the random-coefficient parameters but can have flat regions.

**Standard errors.** Default GMM standard errors assume the moment conditions are correctly specified and use a sandwich estimator. PyBLP gives you these. Report them, but also report the Hessian condition number — a near-singular Hessian is the canonical signal that your random-coefficient parameters are weakly identified, and standard errors that look "reasonable" can mask a posterior surface that is essentially flat in some direction.

**Starting values.** GMM is not convex. Random-coefficient parameters $\theta_2$ live on a high-dimensional surface and the optimizer will happily report a local minimum as the answer. Start from multiple points (PyBLP supports this), keep the best, and *compare the implied elasticities*, not just the GMM objective, across local optima. If two starting values converge to similar objective values but very different elasticity matrices, your parameters are not identified, period.

**Micro-moments.** See next section.

## Micro + macro fusion (Conlon-Gortmaker 2025)

The biggest practitioner-relevant change in BLP in the last five years is the formal framework for combining aggregate market-share data with individual-level survey or clickstream data. RetailCo has both: aggregate weekly sales (the macro data BLP was originally built for) and a panel of customer-level purchase histories with demographics (the micro data classical BLP throws away).

The Conlon-Gortmaker 2025 paper formalizes "micro-moments" — moment conditions of the form "the covariance between income and price among purchasers of product $j$ equals X" or "the share of purchasers of high-end SKUs who are repeat customers is Y." Each such moment is a constraint on the random-coefficient distribution $\theta_2$. With enough micro-moments, you can identify rich heterogeneity in price sensitivity that the macro shares alone cannot pin down.

This matters because the random-coefficient parameters are *exactly* the parameters that classical BLP estimates worst. Macro shares contain limited information about consumer heterogeneity — a flat share of SKU 47 is consistent with everyone being a little bit interested and with a small group being very interested. Micro-moments distinguish these.

PyBLP supports micro-moments natively. The practitioner pattern: enumerate the segmentation dimensions you care about (income, prior purchase category, channel), build moments off the customer-level data for each, and add them to the macro problem. The marginal data is essentially free — RetailCo has already collected it — and the marginal estimation cost is small.

If you have customer-level data and you are not using it in your BLP, you are leaving the highest-ROI accuracy gain on the table. Say this to anyone who pushes back.

## Instruments for BLP

The IV problem in BLP is the same as the IV problem everywhere else (→ Ch. 4): you need exogenous shifters of $p_{jt}$ that don't directly affect $\xi_{jt}$. BLP has a small canon.

**BLP instruments.** The original move: for product $j$ in market $t$, use *functions of competitors' characteristics* — sums of rival product features, counts of products with similar features, etc. The identifying argument: in a Nash-Bertrand pricing game, the price of $j$ depends on its rivals' characteristics through the markup formula, but rivals' characteristics are exogenous to $\xi_{jt}$ (other firms didn't choose their products in response to $j$'s unobserved appeal). This is the workhorse and the source of most BLP point estimates in the literature.

The problem: BLP instruments are often weak (→ Ch. 4) and sometimes invalid (multiproduct firms, common cost shocks). The literature has been quietly aware of this for two decades.

**Cost shifters.** Variation in input prices (rare-earth metals for electronics, cotton for apparel) shifts marginal cost and hence price. Clean when you have them; rare for finished consumer goods.

**Hausman instruments.** Prices of the *same product in other markets*. Argument: common cost shocks across markets shift price; idiosyncratic demand shocks $\xi_{jt}$ do not. The counterargument: national advertising, common brand shocks, supply chain correlation across markets. Use with caution and report robustness without them.

**Differentiation instruments (Gandhi-Houde).** A refinement of BLP instruments using distances in characteristic space, designed to address the weakness problem. PyBLP has these built in. Use them.

**Recentered IV (Borusyak-Hull-Jaravel 2025).** This is the recent move that practitioners should pay attention to. The argument: in many BLP applications, the "instruments" used (sums of competitor characteristics, exposures, etc.) are functions of variables whose *expected value under the assignment process* is itself non-zero and correlated with $\xi_{jt}$. Recentered IV subtracts off this expected value, leaving only the genuinely exogenous variation. Borusyak and Hull have a sequence of papers on this; the 2025 cemmap paper applies the framework explicitly to demand estimation. In settings where you have a credible model of how product characteristics or shocks were assigned to markets (entry, advertising rotation, geographic exposure), recentering can dramatically improve both identification and finite-sample behavior. Treat it as the default refinement on classical BLP instruments going forward.

**Experiments as BLP instruments.** Cross-link to Chapter 2: a randomized coupon campaign in a subset of markets is, formally, an instrument for the BLP price equation in those markets. The first-stage move is the same as in Ch. 2; the second stage just lives inside the BLP outer loop instead of a linear regression. If RetailCo can experiment in some markets and not others, those experiments are the cleanest instruments you will ever get.

## High-dim BLP with ML controls

If RetailCo's product table has 200 characteristics per SKU — brand, screen size, weight, battery life, color, certifications, embedding from product copy — classical BLP creaks. You cannot put 200 variables on the right-hand side of the $\delta_{jt}$ regression without overfitting $\xi_{jt}$ and gutting your identification.

The 2025 arXiv paper on high-dimensional BLP applies the Chernozhukov-style orthogonal-moments framework (→ Ch. 1, Ch. 3) to demand estimation: use Lasso (or another ML regularizer) to control for product characteristics in a *nuisance* step, then construct Neyman-orthogonal moments for the structural parameters $\alpha$ and $\theta_2$. The result is that the structural elasticity estimates are robust to model selection error in the characteristic controls — exactly the property that makes DML work in general.

When to reach for this: you have a wide product feature space, you believe many of those features matter for demand, and you do not want your inference contaminated by which subset you chose to include. When classical BLP is enough: you have a handful of well-understood characteristics (price, size, brand fixed effects), and feature selection is not the binding constraint.

For RetailCo audio, classical BLP is probably enough. For RetailCo apparel — where embeddings from product images and copy contain the substitution-relevant signal and there are thousands of latent dimensions — high-dim BLP earns its keep.

## What goes wrong

**Identification fragility.** BLP identifies $\theta_2$ off curvature in market shares as a function of characteristics, mediated by instruments. If your instruments do not move price *differently for different products* — i.e., if a rival entry shifts everyone's price the same way — you identify the level of $\alpha$ but nothing about its variance. Most "BLP didn't converge" reports are really "BLP is not identified given your instruments."

**Weak instruments.** BLP frequently has many weak instruments (the BLP instruments are a long list of competitor-characteristic functions, many nearly redundant). The diagnostics from Chapter 4 — first-stage F per endogenous variable, Olea-Pflueger thresholds, weak-IV-robust inference — all apply. Run them. The literature has been embarrassingly slow to do so.

**Inner-loop nonconvergence.** The contraction that recovers $\delta_t$ from observed shares can stall if shares are near zero or if the random-coefficient distribution has very fat tails. PyBLP has SQUAREM-accelerated contraction and gives you diagnostics; use them.

**Hessian near-singularity.** The most common silent failure mode. The optimizer converges, the GMM objective is low, the standard errors are printed, and the Hessian condition number is $10^{12}$. This means $\theta_2$ is essentially unidentified along some direction and your elasticity matrix is being held up by floating-point arithmetic. Always inspect the Hessian.

**Micro-moment overconfidence.** Micro-moments are powerful and they are also a way to inject your own beliefs about consumer heterogeneity into the estimates. A micro-moment based on a small subsample of high-value customers is exactly as fragile as the subsample. Report the macro-only estimates alongside the micro-moment estimates; if they disagree wildly, decide which you trust and why.

**Outside-option misspecification.** The market size and the share of the outside option matter enormously. RetailCo's "market" for headphones is not its 230 SKUs — it is the set of all consumers who could have bought headphones from any retailer, including not buying any. Get this wrong by a factor of two and your elasticities are off by a similar factor. Define market size carefully and run sensitivity.

## Worked example: RetailCo's audio category

Setup: 230 SKUs across in-ear, over-ear, and earbuds. Twelve months of weekly sales by region (12 regions × 52 weeks = 624 markets). Product table with brand, type (3-level), driver size, wireless flag, ANC flag, list price. Customer panel with demographics and prior-purchase channel for the subset of buyers we can tie to accounts.

Specification: mixed logit with random coefficients on price and on the wireless flag. Nests by type (in-ear / over-ear / earbuds). Instruments: differentiation instruments (Gandhi-Houde) on rival characteristics, plus prices of the same SKU in non-overlapping geographic markets (Hausman), recentered by the regional advertising-rotation schedule (Borusyak-Hull-Jaravel-style). Micro-moments: covariance of customer income with realized price within each nest, and share of repeat-buyer customers among purchasers of premium SKUs.

```python
import pyblp
import numpy as np

# product_data: one row per (market_id, product_id)
#   columns: shares, prices, x1 (linear chars), x2 (random-coef chars), nesting_ids,
#            demand_instruments0..N (incl. recentered Gandhi-Houde + Hausman)
# agent_data: one row per (market_id, simulated consumer)
#   columns: weights, nodes (Halton draws), demographics (from customer panel)

X1_formulation = pyblp.Formulation('1 + prices + wireless + anc + C(brand)')
X2_formulation = pyblp.Formulation('0 + prices + wireless')

problem = pyblp.Problem(
    product_formulations=(X1_formulation, X2_formulation),
    product_data=product_data,
    agent_formulation=pyblp.Formulation('0 + income'),
    agent_data=agent_data,
    integration=pyblp.Integration('halton', size=1500),  # quasi-MC, not pseudo
)

# Micro-moments: cov(income, price | purchased nest k), one per nest
micro_moments = [
    pyblp.MicroMoment(
        name=f'income_price_cov_nest_{k}',
        value=observed_cov_in_panel[k],
        parts=pyblp.MicroPart(...),
    )
    for k in range(3)
]

results = problem.solve(
    sigma=np.diag([1.0, 0.5]),              # starting values for chol of RC variance
    pi=np.array([[0.1], [0.0]]),            # demographic interactions
    optimization=pyblp.Optimization('l-bfgs-b', {'gtol': 1e-8}),
    iteration=pyblp.Iteration('squarem', {'atol': 1e-14}),
    micro_moments=micro_moments,
    se_type='clustered',
    W_type='clustered',
)

print(results)
print('Hessian condition number:', np.linalg.cond(results.reduced_hessian))

elasticities = results.compute_elasticities()  # J x J per market
own = np.diag(elasticities.mean(axis=0))
cross = elasticities.mean(axis=0) - np.diag(own)
```

What you actually report to the pricing team: a $230 \times 230$ elasticity matrix is unreadable. Aggregate it.

- Own-price elasticities, summarized by nest with quartiles. (Expect a range from $-1.5$ to $-4$ across the catalog; flag the most elastic and most inelastic five SKUs.)
- Cross-price elasticities aggregated to a $3 \times 3$ nest-level matrix: what fraction of the demand lost from a price increase on SKU $j$ goes to SKUs in the same nest vs. other nests vs. the outside option. *This* is the matrix the pricing team can act on.
- For the specific SKU 47 cut they asked about, the full row of the matrix (impact of SKU 47 price on every other SKU's quantity), sorted by magnitude. Report the top 10 cannibalized SKUs and the implied net category revenue change.

Validation: hold out three regions, refit, predict shares in the holdouts, and report the out-of-sample share RMSE and the elasticity matrix correlation between full and held-out fits. If the elasticity matrix moves substantially when you drop three regions, your matrix is overfit and you should regularize the random-coefficient specification or add micro-moments.

How long does this take: on RetailCo's scale (12K product-market observations, 1500 integration nodes, mixed logit with two random coefficients and three nests), one fit is on the order of minutes to tens of minutes on a workstation. Multi-start with 20 starting points is a coffee. Bootstrap for uncertainty on the elasticity matrix is overnight. Plan accordingly; do not promise the pricing team an answer same-day on first ask.

## Practitioner advice, compressed

1. Try plain logit and nested logit first. Read off elasticities. If those are sufficient for the decision (often they are not, but sometimes they are), stop.
2. Move to mixed logit / BLP only when you genuinely need substitution patterns the IIA models cannot deliver.
3. Use PyBLP. Set integration to quasi-MC with $R \geq 1000$. Use differentiation instruments plus recentered IV.
4. If you have customer-level data, fuse it as micro-moments. This is the highest-ROI extension in the last five years.
5. Validate with held-out markets and report the elasticity matrix as a *summary* (own quartiles, nest-level cross-matrix), not a $J \times J$ heatmap.
6. Be honest about the Hessian. A condition number above $10^8$ means some part of $\theta_2$ is not identified.

## Key references

- [Berry, S., Levinsohn, J., Pakes, A. (1995). Automobile prices in market equilibrium. Econometrica.](https://www.jstor.org/stable/2171802) — The original. Dense; read once, refer to often.
- [Berry, S. (1994). Estimating discrete-choice models of product differentiation. RAND J. Econ.](https://www.jstor.org/stable/2555829) — The inversion trick that makes the rest possible.
- [Nevo, A. (2000). A practitioner's guide to estimation of random-coefficients logit models of demand. J. Econ. & Management Strategy.](https://onlinelibrary.wiley.com/doi/abs/10.1111/j.1430-9134.2000.00513.x) — Still the readable on-ramp. Mandatory.
- [Conlon, C., Gortmaker, J. (2020). Best practices for differentiated products demand estimation with PyBLP. RAND J. Econ.](https://onlinelibrary.wiley.com/doi/10.1111/1756-2171.12352) — The current practitioner standard.
- [Conlon, C., Gortmaker, J. (2025). Incorporating micro data into differentiated-products demand estimation with PyBLP.](https://chrisconlon.github.io/site/micro_blp.pdf) — The micro+macro update.
- [Borusyak, K., Hull, P., Jaravel, X. (2025). Recentered instrumental variables for demand estimation. cemmap working paper.](https://www.cemmap.ac.uk/) — Recentered IV applied to BLP. The default refinement on classical instruments going forward.
- [High-dimensional BLP with orthogonal moments (2025). arXiv.](https://arxiv.org/) — Lasso-debiased BLP for wide characteristic spaces.
- [PyBLP documentation.](https://pyblp.readthedocs.io/) — The library. Read the tutorials; they are unusually good for an academic package.
- [Gandhi, A., Houde, J.-F. (2019). Measuring substitution patterns in differentiated-products industries. NBER WP.](https://www.nber.org/papers/w26375) — Differentiation instruments. Built into PyBLP.

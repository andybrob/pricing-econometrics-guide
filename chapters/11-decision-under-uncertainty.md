# 11. From Estimate to Price — Decision Under Uncertainty

## The job you've been handed

It is Wednesday. The pricing committee meets Friday. The SKU on the agenda is a mid-tier RetailCo apparel piece you've been asked to re-price for the back-to-school window. You ran the Chapter 4 weak-instrument workup against last spring's coupon campaign. The first-stage effective F came back at 6.4. The Anderson-Rubin confidence set for the own-price elasticity is $(-\infty, -3.1] \cup [-0.4, +\infty)$ — i.e., unbounded, with a hole in the middle. The point estimate from 2SLS, which you no longer trust, is $\hat\varepsilon_{IV} = -1.8$.

The pricing director has a draft slide that says "Elasticity = -1.8, optimal markup = 56%, recommended price = \$48." He wants you to sign it.

This chapter is what to do instead. It is also the chapter that most pricing teams skip, and the one that — across our experience — costs more revenue than any of the methodological choices in chapters 2 through 10 combined.

## The core idea

The whole guide up to here has been about producing a *posterior over elasticity* — sometimes a tight one (clean RCT, big sample, → Ch. 2), sometimes a wide one (observational with weak instruments, → Ch. 4), sometimes a set without a likelihood at all (AR confidence regions, partial identification, → Ch. 3, 4). Whichever you have, the next step in textbooks is "plug it into the profit function and optimize." This is the unforced error.

The right object is

$$ p^\star = \arg\max_p \; \mathbb{E}_{f(\varepsilon \mid \text{data})} \big[ L\big(\pi(p; \varepsilon)\big) \big], $$

where $\pi(p; \varepsilon)$ is profit at price $p$ given elasticity $\varepsilon$, $f(\varepsilon \mid \text{data})$ is your posterior (or, in the partial-id case, a credible set you have to be honest about), and $L(\cdot)$ is a loss function that is not the identity. Three pieces, all of which the "elasticity = -1.8" workflow gets wrong: the posterior is collapsed to a point, the integral is replaced by evaluation, and the loss is implicitly symmetric.

Treat point estimates as a *summary* of the posterior, not a *plan* derived from it. The summary is for humans. The plan is for the integral.

## Why the point-estimate plug-in fails

Profit, in the textbook constant-elasticity setup with marginal cost $c$, is

$$ \pi(p; \varepsilon) = (p - c) \cdot q_0 \cdot (p/p_0)^{\varepsilon}, $$

and the optimal markup rule is $p^\star/(p^\star - c) = \varepsilon/(\varepsilon + 1)$ for $\varepsilon < -1$. The map from $\varepsilon$ to $p^\star$ is *nonlinear and steep* in the elastic region. An elasticity of $-1.5$ gives a markup of $200\%$ over cost; $-2.0$ gives $100\%$; $-3.0$ gives $50\%$. Plug in your posterior mean and you get one of these. Integrate over a posterior that puts mass on the range $(-3, -1.5)$ and the *expected-profit-maximizing* price is not the price implied by the mean elasticity. By Jensen, with a convex transformation it can be substantially higher; with a concave one, lower.

A concrete RetailCo case: the apparel posterior from the hook has effectively a *bimodal* implied distribution over $p^\star$ — the AR set has mass on highly elastic outcomes (where the right move is a deep cut) and on inelastic outcomes (where the right move is a hike). The plug-in price at $\varepsilon = -1.8$ sits in a region neither half of the posterior supports. It is the worst of both worlds: the price implied by a parameter value the data has actively *failed to identify*.

This is not a corner case. It is the modal pricing decision in any firm with messy identification. When the OLS bias is toward zero (the firm raises prices in response to positive demand shocks, → Ch. 1), the plug-in *underprices*. When the bias is away from zero (clearance dynamics dominate, → Ch. 8), it *overprices*. In neither case does the size of the bias have anything to do with the width of the reported confidence interval, which is what management is reading off the slide.

## Method 1: posterior expected profit

The simplest decision-theoretic move, and the one that should be the default everywhere it is computationally tractable.

1. Get a posterior $f(\varepsilon \mid \text{data})$ over the elasticity. If you ran a Bayesian model (→ Ch. 5, hierarchical demand systems; → Ch. 7, BART/CATE with posterior draws), you have one already. If you ran 2SLS, a quick-and-dirty posterior is a Gaussian centered at $\hat\varepsilon_{IV}$ with the cluster-robust standard error, *provided* your first stage is strong enough that this Gaussian approximation is honest (→ Ch. 4). If it isn't, jump to Method 4.
2. For a grid of candidate prices $p \in \{p_1, \ldots, p_K\}$, compute expected profit by Monte Carlo:

   $$ \widehat{\mathbb{E}\pi}(p) = \frac{1}{S} \sum_{s=1}^S \pi(p; \varepsilon^{(s)}), \quad \varepsilon^{(s)} \sim f(\varepsilon \mid \text{data}). $$

3. Pick $p^\star = \arg\max_p \widehat{\mathbb{E}\pi}(p)$.

```python
import numpy as np

# Posterior samples from upstream model (PyMC, numpyro, bootstrap, etc.)
eps_samples = posterior["elasticity"].values  # shape (S,)
p0, q0, c = 45.0, 1000.0, 22.0                # current price, qty, marginal cost

def profit(p, eps):
    q = q0 * (p / p0) ** eps
    return (p - c) * q

p_grid = np.linspace(30, 70, 81)
exp_profit = np.array([profit(p, eps_samples).mean() for p in p_grid])
p_star = p_grid[exp_profit.argmax()]
```

That is the whole move. Eight lines. The reason most pricing pipelines do not do it is not technical — it is that "optimize against the posterior" is a harder thing to explain on a slide than "elasticity is X, price is Y." We come back to the explanation problem.

## Method 2: asymmetric loss

Expected profit assumes the loss of being wrong is symmetric: dollar lost above $p^\star$ is dollar lost below. In real pricing it almost never is. Three asymmetries, all in the same direction:

- **Reference price effects.** Cut the price today and consumers update their reference point. Raising back to the old price reads as a $\,$hike, not a return. Empirical estimates (Kalyanaram & Winer 1995; Mazumdar, Raj, Sinha 2005) put the asymmetry around $1.5\times$ to $3\times$ — a price reduction "sticks" in consumer perception roughly twice as strongly as the symmetric model assumes.
- **Channel and competitor signaling.** A low price on Amazon or in the weekly circular gets clipped, screenshot, and used as the new ceiling by procurement at every B2B account you have. The pricing director knows this. He may not have the vocabulary.
- **Stock-out and overpromise.** Price too low, demand spikes, you stock out, the lost margin compounds with operational chaos.

The fix is to use an asymmetric loss $L(\pi)$ that penalizes underpricing more than overpricing of the same dollar magnitude. A workable parametric form, with asymmetry parameter $\lambda > 1$:

$$ L(\pi(p; \varepsilon)) = \begin{cases} \pi(p; \varepsilon) & \text{if } p \geq p^\circ(\varepsilon), \\ \pi(p; \varepsilon) - \lambda \cdot \big(p^\circ(\varepsilon) - p\big) \cdot q_0 & \text{if } p < p^\circ(\varepsilon), \end{cases} $$

where $p^\circ(\varepsilon)$ is the profit-maximizing price under elasticity $\varepsilon$ and $\lambda$ is the per-unit reference-price penalty (in dollars of long-run margin per dollar of short-run underprice). At RetailCo apparel, $\lambda$ around 1.5–2.0 is defensible from the brand and channel data. You don't need to be precise — anything strictly greater than 1 already tilts the optimum.

The qualitative consequence: under asymmetric loss, the optimal price under a wide posterior is *not* the posterior mean of the price-maximizing-profit-pointwise. It sits on the *high* side of the price posterior — somewhere between the median and the 75th percentile depending on $\lambda$. **The wider your posterior, the more aggressively you should price toward the conservative (high) end.** This is the opposite of the instinct most pricing teams have, which is to "be safe" by cutting price when uncertain.

Wider posterior, higher recommended price. Memorize this. It is the entire point of the chapter.

## Method 3: conformal prediction for revenue intervals

The committee wants a forecast: "if we set the price to \$52, what will revenue be?" The standard answer is a point forecast with a Gaussian-based interval, which inherits whatever's wrong with your demand model. Conformal prediction (Vovk, Gammerman, Shafer 2005; Lei & Wasserman 2014; Angelopoulos & Bates 2023) gives you a *distribution-free, finite-sample-valid* prediction interval.

The split-conformal recipe for revenue at a candidate price:

1. Hold out a calibration set of historical (price, revenue) observations that the demand model didn't see during fit.
2. For each calibration point, compute the nonconformity score $s_i = |R_i - \hat R(p_i)|$, where $\hat R(\cdot)$ is your model's revenue prediction.
3. Let $\hat q_\alpha$ be the $\lceil (n+1)(1-\alpha) \rceil / n$ empirical quantile of the calibration scores.
4. For a new price $p^\star$, the interval $[\hat R(p^\star) - \hat q_\alpha, \, \hat R(p^\star) + \hat q_\alpha]$ contains the true revenue with probability $\geq 1 - \alpha$, *regardless of whether the demand model is correctly specified*.

```python
# Split-conformal interval for revenue at a candidate price
cal_resid = np.abs(R_cal - revenue_model.predict(p_cal))
q_alpha   = np.quantile(cal_resid, (len(cal_resid) + 1) * 0.9 / len(cal_resid))
R_pred    = revenue_model.predict(np.array([p_star]))[0]
interval  = (R_pred - q_alpha, R_pred + q_alpha)
```

Caveats the marketing material for conformal prediction skips: validity requires exchangeability between calibration and deployment. If the regime has shifted (→ Ch. 10), exchangeability fails and the coverage guarantee fails with it. The right move is *weighted conformal prediction* (Tibshirani et al. 2019) or rolling re-calibration, not pretending the basic recipe still applies. Conformal isn't a substitute for regime monitoring — it is a way to honestly report uncertainty *within* the regime you are willing to assume holds.

The thing conformal buys you, that no other interval does cheaply, is honesty across model misspecification. The asymmetry in Method 2 plus a conformal interval on revenue is enough to give a committee a defensible three-number story without bluffing about the model.

## Method 4: robust optimization

When the posterior is too wide to take seriously, or when there is no likelihood at all (you have an AR confidence set, → Ch. 4, and that is what you have), expected utility is the wrong objective. You want to minimize the *worst case* over a credible set of demand parameters:

$$ p^\star_{\text{robust}} = \arg\max_p \; \min_{\varepsilon \in \mathcal{C}} \; \pi(p; \varepsilon), $$

where $\mathcal{C}$ is the set of demand parameters you are willing to entertain — the AR set, a $95\%$ Bayesian credible region, a Wasserstein ball around the empirical distribution (Bertsimas & Sturt 2020; Esfahani & Kuhn 2018). This is *distributionally robust pricing*.

When this is the right framing:

- High-stakes single-shot decisions (annual contract renewal, year-long list-price freeze).
- Regulated environments where "we optimized against the average but lost money in 30% of states of the world" reads as malpractice.
- Wide posteriors with fat tails — the kind weak-instrument problems produce structurally.

When it is the wrong framing:

- The worst-case elasticity is often economically implausible ($\varepsilon = -0.05$ or $\varepsilon = -15$). Robust optimization will let those tail values drive the decision unless you trim $\mathcal{C}$.
- Repeated low-stakes decisions where averaging is the point (→ Ch. 8 bandits, where expected regret is the right currency).

For the RetailCo hook — AR set $(-\infty, -3.1] \cup [-0.4, +\infty)$ — naive robust optimization gives you a wildly defensive price because $\mathcal{C}$ is unbounded. The honest report is "robust pricing with this credible set is not informative; we need a stronger instrument or an experiment before this SKU should move." That sentence is the deliverable.

## Method 5: guardrails

Whatever method generates $p^\star$, in any production system worth keeping it gets wrapped in constraints. Floors and ceilings (\$30 minimum, MSRP maximum), ramp limits (no more than $\pm 8\%$ per week), brand-consistency constraints (premium SKUs cannot dip below 90% of MSRP), fairness audits (no protected-attribute correlation in CATE-driven personalized prices, → Ch. 7), regulatory constraints (no surge pricing in declared emergencies). These are not afterthoughts. They are the loss function $L$ writ large — they encode the loss of catastrophic prices the model isn't smart enough to know about.

The pattern that works: the optimizer is allowed to recommend any price in the admissible set; the constraints are *hard* (not penalty terms with a Lagrange multiplier the modeler tuned); and the diagnostics report "constraint X bound for SKUs $\{Y\}$" so a human can see when the model wanted to do something the rules wouldn't let it. The same diagnostic is the input to next quarter's argument about whether the rules are too tight.

Constraint binding is information. Treat it that way.

## Method 6: multi-period and sequential design

Today's price affects tomorrow's information set. If RetailCo prices the SKU at \$52 this month, you observe quantity at \$52 and learn about the elasticity *at \$52*. You do not learn equally about elasticity at \$45 or \$60. A myopic optimizer ignores this; a sequential one accounts for the *information value* of each candidate price, not just its immediate profit.

The Bayesian object is the value function

$$ V_t(f_t) = \max_p \; \mathbb{E}_{f_t}\big[ \pi(p; \varepsilon) + \gamma \cdot V_{t+1}(f_{t+1}) \big], $$

where $f_t$ is the current posterior and $f_{t+1}$ is the posterior after observing the next period's data. This is the same machinery as the bandit problems of Ch. 8, plus a planning horizon: the optimal action trades immediate profit against the information gain that improves all future decisions. Practically, this lives along a spectrum:

- **Pure exploitation** (myopic optimizer): fine when the posterior is tight or the horizon is short.
- **Thompson-sampling-style**: sample a posterior draw, optimize against it, repeat. Captures most of the value of sequential design without the computational pain (→ Ch. 8).
- **Full dynamic programming or knowledge-gradient policies**: appropriate when the horizon is long, the posterior is wide, and the cost of information is small relative to the lifetime value of the decision.

The practitioner shortcut: if you cannot solve the dynamic program, deliberately price *slightly off* the myopic optimum to learn about the slope in a direction the historical data is thin. The information value of one quarter at a different price often dwarfs the expected profit difference.

## Method 7: stakeholder translation

Now the part that no methodology paper teaches.

The committee wants a number. You have a posterior, an asymmetric loss, a conformal interval, and possibly the conclusion that the data does not identify the answer. You will not survive the meeting by handing them the posterior.

A pattern that does work, every time we have tried it:

> "If elasticity is $-1.5$, the optimal price is \$58 and revenue at that price is \$110K–130K. If elasticity is $-2.5$, the optimal price is \$44 and revenue at that price is \$95K–115K. Our current best estimate splits the difference between these worlds, weighted toward the more elastic case. Given the cost of pricing too low — reference price effects, channel reaction — we recommend pricing at \$52, which is the optimum under a posterior-weighted asymmetric loss. The downside if we are wrong by one of the two scenarios above is bounded at roughly \$15K of revenue per month; the downside of pricing at the point-estimate \$48 in the conservative-elasticity world is about \$28K per month, mostly through reference-price drag in subsequent quarters."

Three scenarios — conservative, base, aggressive — tied to posterior quantiles (e.g., 25th, 50th, 75th percentile of the elasticity distribution). Optimal price under each. Revenue range under each (conformal). A recommended price that is the *integrated* answer, plus an explicit sentence about why it sits on the high side of the range. This is how you keep "the model said \$48" out of the slide deck.

When you have only a partial-id set (the AR hook), the structure changes:

> "Our current data does not identify whether this SKU is elastic or inelastic. Under any elastic specification we would cut price; under any inelastic specification we would hold or raise. The honest decision is to either (a) hold price flat for one more quarter and run the experiment in Ch. 2 to identify which regime we're in, or (b) move price in a direction we can defend on non-econometric grounds — brand strategy, inventory, competitive — and treat the next quarter's revenue as the experiment that resolves the ambiguity."

This is not a hedge. It is the deliverable. "The model said X" is the death of good pricing — particularly when the model didn't say it, you did, on its behalf, by collapsing a posterior nobody asked you to collapse.

## What goes wrong

A short field guide.

**Pretending the posterior is tighter than it is.** Reporting standard-error-based intervals from 2SLS when the first stage is weak (→ Ch. 4). The downstream price decision inherits the over-confidence and the asymmetric-loss correction does no work because the posterior pretends to be a delta.

**Confusing the posterior over $\varepsilon$ with the posterior over $p^\star$.** They are not the same distribution and they are not symmetrically related. A 95% interval on $\varepsilon$ implies an asymmetric 95% interval on $p^\star$, sometimes severely so. Sample the posterior, transform, then summarize — never summarize then transform.

**Letting the constraint set carry the load.** "Our optimizer recommended \$31 but the floor is \$45, so we priced at \$45" is a tell that the optimizer wasn't right but the floor saved you. Investigate why. Either the model is wrong (regime drift, → Ch. 10) or the floor is too high (an old guardrail that no longer reflects strategy). Don't paper over it.

**Aggressive pricing under wide posteriors.** Wide posteriors call for *more conservative* (toward high price, under asymmetric loss) decisions. The instinct to "be bold when uncertain" is exactly backwards in a setting with reference-price asymmetry.

**"The model said."** No it didn't. You did. Own it.

## Worked example: RetailCo apparel SKU, three posteriors

Same SKU, three identification scenarios:

| Scenario | Posterior over $\varepsilon$ | $p^\star$ at posterior mean | $p^\star$ under expected profit | $p^\star$ under asymmetric loss ($\lambda=2$) |
|---|---|---|---|---|
| (a) Clean RCT (→ Ch. 2) | $\mathcal{N}(-1.8,\,0.15)$ | \$50 | \$50 | \$51 |
| (b) Weak IV (→ Ch. 4), strong-ish | $\mathcal{N}(-1.8,\,0.6)$ | \$50 | \$52 | \$55 |
| (c) Weak IV, AR set unbounded | $(-\infty,-3.1] \cup [-0.4,\infty)$ | \$50 (meaningless) | undefined | robust: "do not move" |

In (a), the plug-in and the full posterior-expected-profit answers agree to within a dollar. The asymmetric loss costs you another dollar of "conservatism" you should be happy to pay.

In (b), the plug-in answer is \$50, the expected-profit answer is \$52 (Jensen + the convex tail of the elasticity-to-price map), and the asymmetric-loss answer is \$55. The gap between \$50 and \$55 is the entire point of this chapter. If the firm runs the plug-in pipeline, it underprices by 10% on every SKU where the posterior is moderately wide and the loss is asymmetric, which describes most of the catalog. Multiplied across SKUs, this is real money — at RetailCo's scale, low-eight-figures of annual revenue from a workflow change that adds eight lines of Python.

In (c), the right answer is "do not move price on the basis of this analysis." The robust optimization formalizes it; the honest committee conversation delivers it. Treating it as a number to plug in produces the worst expected outcome of the three, because the false confidence becomes the basis for SKUs across the catalog that are in the same identification regime.

## Key references

- [Berger, J. (1985). Statistical Decision Theory and Bayesian Analysis. Springer.](https://link.springer.com/book/10.1007/978-1-4757-4286-2) — The canonical reference for posterior-based decisions and asymmetric loss. Chapter 4 is the one to read.
- [Bertsimas, D., & Sturt, B. (2020). Computation of exact bootstrap confidence intervals. INFORMS J. Computing.](https://pubsonline.informs.org/doi/10.1287/ijoc.2019.0913) — Distributionally robust optimization as it shows up in operations and revenue management.
- [Esfahani, P. M., & Kuhn, D. (2018). Data-driven distributionally robust optimization using the Wasserstein metric. Math. Programming.](https://link.springer.com/article/10.1007/s10107-017-1172-1) — The current state of the art on tractable robust optimization with statistical guarantees.
- [Angelopoulos, A. N., & Bates, S. (2023). Conformal prediction: a gentle introduction. Foundations and Trends in ML.](https://www.nowpublishers.com/article/Details/MAL-101) — The practitioner-oriented tour of conformal methods, with code.
- [Tibshirani, R. J., Foygel Barber, R., Candès, E., & Ramdas, A. (2019). Conformal prediction under covariate shift. NeurIPS.](https://proceedings.neurips.cc/paper/2019/hash/8fb21ee7a2207526da55a679f0332de2-Abstract.html) — When exchangeability fails, which is the regime-shift case of Ch. 10.
- [Kalyanaram, G., & Winer, R. S. (1995). Empirical generalizations from reference price research. Marketing Science.](https://pubsonline.informs.org/doi/10.1287/mksc.14.3.G161) — Foundational summary of the asymmetric reference-price effect that drives Method 2.
- [Russo, D., Van Roy, B., Kazerouni, A., Osband, I., & Wen, Z. (2018). A tutorial on Thompson sampling. Foundations and Trends in ML.](https://www.nowpublishers.com/article/Details/MAL-070) — The bridge between the static-decision view of this chapter and the sequential view of Ch. 8.

→ Ch. 12 is about what happens after you commit: your pricing decision generates the next quarter's data, the validation loop catches the cases where this chapter's recommendation was wrong, and the cycle repeats. Decision under uncertainty without backtesting is just confident guessing with extra steps.

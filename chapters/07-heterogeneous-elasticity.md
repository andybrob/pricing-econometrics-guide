# 7. Heterogeneous Elasticity & Personalized Pricing

## The job you've been handed

The pricing team at RetailCo has read a McKinsey deck. They want to "personalize." Marketing has read the same deck and wants segment-level offers — three to five buckets, nothing fancy. Legal has read a different deck — the one with "Princess Cruises" and "Staples zip code pricing" in the case studies — and wants none of it. You are sitting in the middle, and someone is asking you whether the coupon experiment from Chapter 2 can be sliced into a *personalized* recommendation. What can you actually deliver, and what's the half-life of the answer once it touches production?

This chapter is about estimating elasticity *by customer*, the methods that do it credibly, and the considerably larger set of methods that look like they do it credibly until you ship them.

## Core idea: from average elasticity to $\tau(x)$

The thing you estimated in Chapter 2 was a scalar — one elasticity for the population of compliers. The thing you want now is a function. Define the conditional average treatment effect of a price change from $p_0$ to $p_1$ on a customer with feature vector $x$:

$$ \tau(x) = \mathbb{E}[Y(p_1) - Y(p_0) \mid X = x]. $$

Read $Y$ as log quantity, revenue, or purchase probability — whatever maps to the decision. The pricing decision is no longer "should we cut the price?" but "for which customers does cutting the price pay?" Three concrete applications, in order of how often they actually pay off at RetailCo:

1. **Targeted coupons.** You have a fixed coupon budget. Send it to customers with the largest $|\tau(x)|$ in conversion terms. This is the *ranking* problem — you don't need to know the elasticity in numbers, only the order.
2. **Segment-level pricing.** Cluster customers into 3-5 segments and set a price per segment. Most "personalized pricing" deployments collapse to this, and that's usually the right answer.
3. **Lapse-risk pricing.** Subscription renewals where some customers are price-sensitive at renewal and some are not. The CATE here is the difference between "would have churned at the higher renewal price" and "would have stayed regardless."

Per-customer prices on the open web are rare for a reason — covered under guardrails. The math is the same; the deployment differs by an order of magnitude in legal and reputational risk.

## Two regimes

**Regime A: heterogeneity from experiments.** You have a randomized coupon (→ Ch. 2) or a randomized geo (→ Ch. 6). Assignment $Z$ is independent of $X$ by construction. You want to learn how the treatment effect varies with $X$. The identification is essentially free; the statistical problem is finding signal in a high-dimensional $X$ when the per-customer effect is small. This is the regime you should mostly be in.

**Regime B: heterogeneity from observational data.** No experiment. You assume that conditional on $X$, residual price variation is exogenous (the Ch. 3 DML assumption), and push that into a heterogeneous estimator. This inherits every confounder DML inherits, plus a substantial overfitting problem from letting the model find variation across customers that may just be noise. If Ch. 3 left you uneasy about average DML, observational CATE should leave you considerably more so.

Geo experiments (→ Ch. 6) sit awkwardly in between: assignment is exogenous at the geo level but the unit of randomization is not the customer, so you can identify market-level heterogeneity (urban vs. rural, by DMA) but not individual heterogeneity. Don't oversell what geo gives you here.

## Methods

### Causal forests and Generalized Random Forests

Wager and Athey (2018) adapted random forests to estimate $\tau(x)$ pointwise. The trees are built to maximize heterogeneity in treatment effect rather than prediction accuracy, and the "honest" splitting rule — using one subsample to choose splits and another to estimate the leaf-level effect — gives valid pointwise confidence intervals under regularity conditions. Athey, Tibshirani, and Wager (2019) generalized this to estimate any locally-linear quantity, including IV-style estimands with an instrument. In Python: `econml.dml.CausalForestDML`. In R: the `grf` library, which is the more mature implementation.

```python
from econml.dml import CausalForestDML
from sklearn.ensemble import GradientBoostingRegressor, GradientBoostingClassifier

# Y: outcome (log_q or conversion); T: treatment (coupon assignment or log_p);
# X: features to learn heterogeneity over; W: nuisance controls
est = CausalForestDML(
    model_y=GradientBoostingRegressor(),
    model_t=GradientBoostingClassifier(),  # binary assignment
    discrete_treatment=True,
    n_estimators=2000,
    min_samples_leaf=50,
    honest=True,
)
est.fit(Y, T, X=X, W=W)
tau_hat = est.effect(X_new)
lb, ub = est.effect_interval(X_new, alpha=0.05)
```

Opinionated take: causal forests are widely overhyped relative to the value they actually deliver. They are well-engineered, have honest confidence intervals, and produce smooth, plausible-looking heterogeneity surfaces. They also overfit when true heterogeneity is weak, which is most of the time in pricing. When a causal forest fits to a coupon experiment and the heterogeneity "explains" 4% of $\tau$-variance, the surface is mostly noise dressed in a respectable estimator. Use them, but stress-test (below).

### DR-Learner and Orthogonal / Doubly Robust forests

When you have an IV — which, if you read Ch. 2, you do — the version you want is **Doubly Robust** or **Orthogonal Random Forest** (Oprescu, Syrgkanis, Wu 2019; `econml.orf.DROrthoForest`, `econml.dr.DRLearner`). The "DR" matters for two compounding reasons:

1. **Double robustness:** the estimator is consistent for $\tau(x)$ if *either* the outcome model *or* the propensity/instrument model is correctly specified — not both. The closest thing to a free lunch ML-causal inference offers.
2. **Orthogonalization** (Neyman sense): small errors in the nuisance models don't first-order contaminate the CATE estimate. The DML trick (→ Ch. 3) generalized to heterogeneity.

```python
from econml.dr import DRLearner
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

est = DRLearner(
    model_propensity=RandomForestClassifier(),
    model_regression=RandomForestRegressor(),
    model_final=RandomForestRegressor(),   # this learns tau(x)
    cv=5,
)
est.fit(Y, T, X=X, W=W)
tau_hat = est.effect(X_new)
```

For coupon experiments with imperfect compliance (i.e., all of them), DR estimators with assignment as instrument and realized price as treatment are the right default. CausalForestDML is the right default when treatment is randomly assigned *and* fully observed.

### Meta-learners

Künzel, Sekhon, Bickel, Yu (2019) framed CATE estimation as a *meta-problem*: you can use any regression as a building block. Four variants matter:

- **S-learner:** one regression $\hat\mu(x, t)$ with treatment as a feature; $\hat\tau(x) = \hat\mu(x, 1) - \hat\mu(x, 0)$. Cheap, biased toward zero when treatment effects are small. Often performs surprisingly well because the regularization shrinks $\tau$ toward zero, which is the right prior.
- **T-learner:** fit $\hat\mu_1$ on treated and $\hat\mu_0$ on control separately; difference them. Works when arms are balanced; falls apart when one arm is much smaller.
- **X-learner:** T-learner with a propensity-weighted correction that uses the larger arm to denoise the smaller. Good when arms are imbalanced (coupon went to 10% of users).
- **R-learner** (Nie & Wager 2021): the "fit nuisance models, residualize, regress residuals" idea of DML at the CATE level. Loss:

$$ \hat\tau = \arg\min_\tau \mathbb{E}\left[\left(\tilde Y - \tau(X) \tilde T\right)^2\right], $$

where $\tilde Y, \tilde T$ are out-of-fold residuals of outcome and treatment on $X$. The R-learner is the right default for pricing CATE: it inherits DML's orthogonalization, handles continuous treatments cleanly (matters when treatment is realized log-price, not binary assignment), and the `model_final` knob controls heterogeneity flexibility — lasso for sparse $\tau(x)$, forest for nonlinear $\tau(x)$.

```python
from causalml.inference.meta import BaseRRegressor
from sklearn.ensemble import GradientBoostingRegressor

rlearner = BaseRRegressor(
    learner=GradientBoostingRegressor(max_depth=3),  # final tau model
    control_name=0,
)
rlearner.fit(X=X, treatment=T, y=Y)
tau_hat = rlearner.predict(X_new)
```

Pragmatic ranking for RetailCo: R-learner ≈ DR forest > X-learner > causal forest > T-learner > S-learner. Where ≈ means "use whichever your team is comfortable debugging."

### Conformal CATE intervals

Pointwise honest intervals from causal forests are asymptotic. With small samples, weak heterogeneity, and the feature distributions you actually see in retail data, coverage is often worse than nominal. Lei and Candès (2021) and Alaa and van der Schaar (2023) developed **conformal** intervals for treatment effects that give *finite-sample, distribution-free* coverage, at the price of being wider.

For personalized pricing this matters because per-customer errors compound. Price ten million customers, bias the CATE on the 10% with the largest absolute effect, and you lose more money than you'd ever gain on the well-estimated middle. Conformal intervals feed directly into a decision rule (→ Ch. 11): default to the population price when the CATE interval crosses zero, deviate only when the customer-level evidence is strong. Intervals are 1.5-3× wider than asymptotic; that width is what buys you sleep.

### Policy learning and the ranking-vs-estimation tradeoff

Estimating $\tau(x)$ is harder than ranking customers by $\tau(x)$, and ranking is often all the decision needs. Fixed budget of 100K coupons, decision rule "send to top 100K by $\hat\tau(x)$" — whether $\hat\tau(x)$ is 0.04 or 0.07 doesn't matter; the *order* matters.

Athey and Wager (2021) develop **doubly robust direct policy learning**: instead of estimating $\tau$ then thresholding, directly learn a policy $\pi(x) \in \{0, 1\}$ maximizing the DR value estimate

$$ V(\pi) = \mathbb{E}\left[\pi(X) \cdot \widehat{\tau}_{DR}(X)\right] $$

over a policy class (linear, trees). Consistent for the optimal in-class policy under weaker conditions than full CATE estimation. `econml.policy.DRPolicyTree` implements it.

Practical implication: when the decision is who-gets-the-coupon, fit a policy directly. When the decision is what-price-to-set, you need $\tau$ in numbers, and the conformal-interval-plus-decision-rule above is the cleaner construction.

## What goes wrong

**You "found heterogeneity" and it's noise.** The number one failure mode. Your causal forest produces $\tau(x)$ varying from $-0.3$ to $-2.8$ and you write a deck. Run the **best linear projection** test in `econml`: regress $\hat\tau$ on $x$, check joint significance against a placebo where you permute the treatment label. If the permutation null produces heterogeneity of similar magnitude, you have noise. This catches more dead projects than any other diagnostic.

**Overfitting to one campaign.** The customers who redeemed are not a random sample of compliers — they had time, an empty inbox, the right mood. Heterogeneity learned on one campaign often does not transfer. Validate on a *held-out future campaign*, not a held-out split of the same campaign.

**Treating CATE as elasticity.** $\tau(x)$ from a coupon experiment is the conditional LATE on assignment-induced price variation, not the elasticity of the demand curve at the customer's prevailing price. They coincide under monotonicity and stable preferences; they diverge under reference-price effects, anticipation, or stockpiling (→ Ch. 2).

**Fairness audits you didn't run.** Run before deployment, not after. For each protected attribute, check whether $\hat\tau(x)$ varies systematically with it and whether the implied policy produces correlated differential prices. True even if the attribute is *not* in your feature set — proxies are everywhere. Zip code proxies race almost perfectly in the US; device type proxies income; browser proxies age. Staples / Princess Cruises are not stories about including race in a model; they are stories about not auditing the implied policy.

**Deployment drift.** $\tau(x)$ is estimated on a particular distribution of $X$ at a particular set of background prices. Both move. Retrain quarterly with monitoring on predicted-vs-realized lift, or your model is decaying invisibly.

**The math is correct but the deployment fails.** Production CATE systems fail more often than they succeed. Math passes review; the customer-data join is a day stale; segment definitions drift; a downstream system rounds prices to friendly numbers and wipes out the predicted lifts. Build a kill switch and a holdout that keeps reporting population-level lift against personalization.

## Guardrails: legal, optical, practical

The reason "personalized pricing" is mostly segment-level pricing in production is that most jurisdictions and brands cannot tolerate the visible artifacts of true per-customer pricing. The cautionary tales:

- **Staples (2012).** WSJ showed Staples.com displaying different prices by inferred location; customers near competitors got lower prices, which correlated with income. No specific US law broken (most pricing discrimination is legal), but the optics were terminal. Pricing discipline scaled back across the industry that quarter.
- **Princess Cruises and the cruise-line class actions.** Differential pricing by state and customer profile, surfaced in litigation. Not a model failure; a disclosure failure.
- **Uber surge by neighborhood.** Surge multipliers correlated with race-of-neighborhood, with the obvious press cycle.

The practical rules at RetailCo:

1. **Never use protected attributes directly.** Race, gender, religion, age (in many uses), national origin, disability. This is law in most jurisdictions.
2. **Audit proxies.** Zip code, device, browser, language. They are not legally protected but they often correlate with protected attributes strongly enough that the implied policy will be challenged.
3. **Be ready to explain price differences in plain English.** "We offered a deeper discount to customers who hadn't purchased in 18 months" lands. "Our model identified your segment as price-elastic" does not.
4. **Cap and floor the personalization.** Maximum 10-15% deviation from list, in either direction. The expected revenue uplift from going beyond that band is small and the deployment risk is large.
5. **Prefer offers to prices.** A coupon a customer chooses to redeem reads differently than a price they see displayed. Same economics, different optics. This is the whole reason Chapter 2 exists.

None of this is moralizing. It is the operating envelope. The data scientist who treats it as orthogonal to the modeling work is the one whose project gets killed in legal review at week 11.

(The action-set discussion — bandits and online learning over a richer space of price moves — picks up in Ch. 8. Turning $\tau(x)$ into a price under uncertainty is Ch. 11.)

## Worked example: RetailCo coupon experiment, sliced

Back to the headphone coupon experiment from Ch. 2. Five arms, 200K customers, two-week window, $\hat\varepsilon_{IV} \approx -2.3$. The pricing team wants to know if they can do better than blanket couponing.

Customer features: prior-90-day purchase count, channel (paid social / SEO / direct), category affinity, tenure bucket, recency. Forty-odd features after one-hot encoding. No protected attributes; zip code excluded by policy.

Fit a `DRLearner` with assignment-as-instrument, realized price as treatment, conversion as outcome. Cross-fit, 2000-tree final.

Diagnostics, in order:

1. **Best linear projection of $\hat\tau$ on $x$:** F-test against permutation null. Real signal: $p < 0.001$.
2. **Top features:** recency, prior-90-day purchases, tenure bucket. Channel barely matters. Category affinity matters a little.
3. **Permutation null:** apparent heterogeneity drops to noise levels. Good.
4. **Heterogeneity magnitude:** top-tertile $\hat\tau$ is roughly 2.5× bottom-tertile. Real, not enormous.
5. **Conformal intervals (Alaa-van der Schaar):** about half of customers have intervals that cross zero. Personalization is signal on the other half.

Decision: rather than personalize per-customer, **target the top-tertile by predicted $\hat\tau$**. Conversion lift from a 15% coupon is ~4.4pp in the top tertile vs. ~1.1pp in the bottom. Reallocating budget to the top tertile delivers roughly 70% of the lift at 33% of the margin cost. Pricing gets a defensible recommendation, marketing gets three segments, legal signs off because the targeting features (recency, tenure, purchase count) are not protected-attribute proxies.

What you did *not* do: deploy a per-customer price. The estimator could produce one; the deployment risk and the wide conformal intervals on half the customers would have eaten the gains.

## Key references

- [Wager, S., Athey, S. (2018). Estimation and inference of heterogeneous treatment effects using random forests. JASA.](https://www.tandfonline.com/doi/abs/10.1080/01621459.2017.1319839) — Causal forests, the foundation.
- [Athey, S., Tibshirani, J., Wager, S. (2019). Generalized random forests. Annals of Statistics.](https://projecteuclid.org/euclid.aos/1547197251) — GRF; IV-CATE; the R `grf` library.
- [Oprescu, M., Syrgkanis, V., Wu, Z. S. (2019). Orthogonal Random Forest for Causal Inference. ICML.](https://proceedings.mlr.press/v97/oprescu19a.html) — DR/orthogonal forests, the version to use when you have an IV.
- [Künzel, S. et al. (2019). Metalearners for estimating heterogeneous treatment effects using machine learning. PNAS.](https://www.pnas.org/doi/10.1073/pnas.1804597116) — S/T/X-learners. Read once.
- [Nie, X., Wager, S. (2021). Quasi-oracle estimation of heterogeneous treatment effects. Biometrika.](https://academic.oup.com/biomet/article/108/2/299/5911092) — The R-learner. The right default for pricing CATE.
- [Athey, S., Wager, S. (2021). Policy learning with observational data. Econometrica.](https://onlinelibrary.wiley.com/doi/abs/10.3982/ECTA15732) — Doubly-robust direct policy learning; the ranking-vs-estimation framework.
- [Lei, L., Candès, E. (2021). Conformal inference of counterfactuals and individual treatment effects. JRSS-B.](https://academic.oup.com/jrsssb/article/83/5/911/7056087) — Distribution-free intervals on CATE.
- [Alaa, A., van der Schaar, M. (2023). Conformal Meta-learners for Predictive Inference of Individual Treatment Effects. NeurIPS.](https://arxiv.org/abs/2308.14895) — Conformal CATE for meta-learners; the version that wraps EconML / CausalML cleanly.
- [EconML library documentation.](https://econml.azurewebsites.net/) — Production-grade Python implementation of every method in this chapter.
- [CausalML library documentation.](https://causalml.readthedocs.io/) — Uber's open-source CATE library; the easier on-ramp for meta-learners.

[^1]: A practitioner heuristic from too many deployments: if your CATE model fits well on training data, refits to a similar fit on a future campaign, and the *top-tertile lift* generalizes, you have something. If only the overall fit holds and the top-tertile ranking shuffles, you have a regression-to-the-mean problem dressed as personalization, and the production lift will be a fraction of what the offline metric suggested.

[^2]: A short list of things people call "personalization" that are not CATE estimation: rule-based segmentation from the marketing team (fine, but don't oversell it), prediction of who will buy at the current price (a propensity model, not a treatment effect), customer-lifetime-value-weighted blasts (a different optimization). All useful. None of them answer "for whom is this price change worth making."

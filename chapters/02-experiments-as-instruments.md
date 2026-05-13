# 2. Experiments as Instrument Factories

## The job you've been handed

You read Chapter 1 and now you know that regressing $\log q$ on $\log p$ gives you a number, just not the number you wanted. The natural next thought is: fine, I'll randomize price. Then you walk it down the hall to legal, marketing, and the brand team, and you learn that you cannot. Not in most retailers, not in most subscription businesses, not in most marketplaces. Charging two customers different prices for the same SKU at the same moment is somewhere between a regulatory landmine and a PR one, and your CMO would rather you didn't.

What you *can* do is run a coupon. And a coupon, properly randomized, is a price experiment in disguise.[^1]

## The core idea

You can't randomize price. You can randomize *eligibility for a discount*. Some customers get a 15%-off code in their inbox; some don't. The ones who got it and chose to use it paid a lower price. The ones who got it and didn't use it paid full price. The ones who didn't get it paid full price too.

That's not a clean price experiment — compliance is partial, and the people who redeem are not a random subset of those who were offered. But the *assignment* is random, and that is the only thing instrumental variables actually require. Assignment becomes an instrument $z$ for realized price paid $p$, and the second stage tells you something about how $q$ moves with $p$.

The thing you identify is not the average elasticity in the population. It is the elasticity *among the compliers* — the customers who redeemed because they got the code, and would not have bought (or would have bought at full price) otherwise. This is the local average treatment effect (LATE) of Imbens and Angrist. For pricing it is often exactly what you want: you are deciding whether to run more coupons, and the people who responded to this one are a reasonable proxy for the people who will respond to the next one.

The price for getting this clean identification is that you only learn about a slice of the demand curve, and that slice sits *below* the prevailing price. We'll come back to this.

## Method: the two-stage setup

Let $z_i \in \{0, 1\}$ be the randomized coupon assignment for customer $i$ (or 1-of-K for multiple discount depths — more on that below). Let $p_i$ be the realized log price they paid, $q_i$ their realized purchase outcome (units, or a binary purchase indicator), and $x_i$ a vector of pre-treatment covariates.

The structural demand equation, from Chapter 1, is

$$ \log q_i = \alpha + \varepsilon \log p_i + \beta' x_i + u_i. $$

Endogeneity is $\mathrm{Cov}(\log p_i, u_i) \neq 0$. We fix it by replacing $\log p_i$ with its projection on $z_i$.

**First stage.** Regress realized log price on assignment plus controls:

$$ \log p_i = \pi_0 + \pi_1 z_i + \gamma' x_i + v_i. $$

The coefficient $\pi_1$ is the average reduction in log price caused by being assigned a coupon. It is mechanically smaller than the discount depth, because not everyone redeems. If a 15%-off code is redeemed by 30% of recipients, $\pi_1 \approx 0.3 \cdot \log(0.85) \approx -0.049$. That is your *real* price variation, and it is small. Hold that number — the entire experiment's statistical power flows from it.

**Second stage.** Use $\widehat{\log p_i}$ from the first stage as the regressor:

$$ \log q_i = \alpha + \varepsilon \, \widehat{\log p_i} + \beta' x_i + u_i. $$

The IV estimate of $\varepsilon$ is identified under three assumptions: (i) relevance, $\pi_1 \neq 0$ — your coupon actually moved price; (ii) exclusion, $z_i$ affects $q_i$ only through $p_i$ — assignment doesn't move demand on its own; (iii) monotonicity, no "defiers" who buy at full price specifically because they were offered a discount. (i) you check with a first-stage F (→ Ch. 4). (ii) is where notification effects bite, below. (iii) is usually fine in coupon settings.

```python
from linearmodels.iv import IV2SLS

# y: log quantity (or purchase indicator)
# p: log realized price
# z: coupon assignment (1 if assigned, 0 otherwise)
# x: controls (segment, channel, prior purchase)
res = IV2SLS(dependent=df["log_q"],
             exog=df[["const"] + x_cols],
             endog=df["log_p"],
             instruments=df["z"]).fit(cov_type="robust")

print(res.first_stage)   # check F-stat here
print(res.params["log_p"])  # this is ε
```

That's the shape of it. Two regressions, one library call, and most of the work is upstream — designing the experiment well enough that the first stage isn't anemic.

## Repeated 2SLS for discrete choice

The clean linear story above works when $q$ is continuous or when you're willing to use a linear probability model. If you want a proper discrete choice setup — purchase / no-purchase modeled as logit or probit with price entering the utility function — IV gets harder, because plugging $\hat p$ into a nonlinear second stage no longer gives you a consistent estimate. (The "forbidden regression" warning in any econometrics textbook.)

The repeated-2SLS construction from the Under the Null post[^2] handles this by alternating. Sketch:

1. Initialize $\hat\varepsilon$ from a naive logit on observed prices.
2. Compute, for each customer, the implied utility from the current $\hat\varepsilon$ and predicted probabilities.
3. Construct a control function from the first-stage residuals $\hat v_i$, or alternatively, run a 2SLS on a linearized transformation of the choice probabilities.
4. Update $\hat\varepsilon$ from this 2SLS step.
5. Repeat to convergence.

Under regularity conditions (Athey, Imbens, and Wager have a small ecosystem of papers on this[^3]) the iteration is a contraction and converges to the same point you'd get from a properly-specified control function or full-information ML estimator. In practice you should treat it as a working alternative to BLP-style structural estimation (→ Ch. 5) when you have one product, one experiment, and don't want to write out a full demand system.

The honest practitioner take: for most "what's the elasticity of this SKU?" questions, the linear 2SLS on a binary purchase outcome is good enough, and you reach for the repeated-2SLS or control-function machinery when nonlinearity in the choice probability is doing real work — typically because you're combining several treatment arms with very different redemption rates.

## Designing for richer estimation

A single 15%-off coupon gets you a single point on the demand curve. That is enough to justify or kill *that specific* coupon, and not much else. If you want a curve, you need variation in the depth.

The pattern that works:

- Run **multiple arms** at, say, 5%, 10%, 15%, 20% off, plus a holdout. Each arm gives you a different first-stage $\pi_1$. With four arms you can identify curvature — whether elasticity is constant or whether the marginal customer at 20% off is much more price-sensitive than the one at 5%.
- **Re-randomize each campaign.** Power per campaign is usually mediocre (first stages are weak because compliance is partial). Treat the program as a sequence of experiments and pool — meta-analyze across campaigns, or estimate elasticity as a hierarchical model with campaign-level random effects.
- **Vary depth across categories**, not just within. A category where 20% off barely moves redemption is one where you should run *deeper* discounts in the next round; categories where 5% off saturates redemption don't need deep arms.

The temptation is to run one big campaign with one discount depth and read off the elasticity. That gives you a slope at one point and tells you nothing about curvature, which is exactly the wrong thing when the pricing team's next question is "what if we cut 25%?" (→ Ch. 11).

## What goes wrong

**Notification effects.** The email itself moves demand — the recipient sees your brand, remembers the SKU, and converts whether or not they use the code. This violates exclusion. The fix is a *notification-only* arm: same creative, no usable code. The identifying contrast is then redeemers vs. notified-non-redeemers. Without this arm you cannot separate the discount effect from the reminder effect, and IV almost always reads more elastic than the truth.

**Extrapolation, again.** Coupons generate variation strictly *below* current list price. You learn what happens at $p, 0.95p, 0.9p, 0.85p$, not at $1.05p$. The curve above is identified only by the functional form you impose. Treat the estimate as a downside-only object until you have honest upside variation (→ Ch. 6 for geo experiments; → Ch. 11 for living with the asymmetry).

**Weak first stage.** Low redemption rates make $\pi_1$ small and the IV estimate noisy and biased toward OLS in finite samples. A first-stage F below the conventional 10 (or the Olea–Pflueger thresholds) is a flashing red light. Diagnostics are deferred to Chapter 4 — for now, check the F and report it.

**Compliers vs. the population.** Your IV estimate is the elasticity of customers who redeem *because* of the randomization. Run coupons only on dormant customers and that's whose elasticity you measure — not your core base. Be explicit about who the compliers are (→ Ch. 7).

**Stockpiling.** A coupon can pull future purchases forward. A one-week measurement window overstates the incremental effect. Use a longer window or a per-customer panel pre/post.

## Worked example: RetailCo's headphone SKU

RetailCo runs a campaign on a $\$120$ consumer-electronics SKU — wireless headphones, moderate margin, no active competitor promotion. The pricing team wants an elasticity to feed into a Q3 pricing review.

Design: 200K customers in the eligible audience. Five arms of 40K each — control (no email), notification-only (email, no code), 10% off, 15% off, 20% off. Coupons valid two weeks. Outcome: purchase within the two-week window.

Results (illustrative):

| Arm | Redemption rate | Conversion rate |
|---|---|---|
| Control | — | 1.8% |
| Notification only | 0% | 2.4% |
| 10% off | 22% | 3.1% |
| 15% off | 31% | 3.6% |
| 20% off | 38% | 4.2% |

Naive OLS of $\log q$ on $\log p$ across all 200K customers, using the realized price (full price for non-redeemers, discounted price for redeemers), gives $\hat\varepsilon_{OLS} = -0.6$. Inelastic. The pricing team starts drafting a price *increase*.

Pool the three discount arms against the notification-only arm and run IV with assignment as the instrument. The first-stage F is around 480 (high — coupon depth is a strong predictor of realized price). The IV estimate is $\hat\varepsilon_{IV} = -2.3$. Elastic. A 5% price increase would lose meaningful revenue, not gain it.

Why did OLS understate? Because in the observational tail, the customers paying lower prices were customers RetailCo had already targeted with markdown decisions in response to soft demand — the simultaneity bias from Chapter 1, exactly. The experiment broke that correlation, and the answer changed sign in terms of revenue impact.

A subtler check: the notification-only arm converted at 2.4% vs. 1.8% in pure control. About a third of the apparent lift from the 10%-off arm is brand contact, not price. If you'd compared the 10%-off arm to *pure* control instead of to notification-only, your IV would have absorbed that contact effect and given you a noticeably more elastic number. Build the notification arm.

## Practical: the cost of doing this right

A coupon experiment is not free. The direct cost is foregone margin on redeemers — for the campaign above, roughly $\$40K$. The bigger cost is the campaign slot itself: pricing experiments compete with marketing for inventory in the email queue, and marketing usually wins that fight.

Power calculations matter and they are not the calculations a marketing analyst typically runs. The relevant power is not "can I detect a 0.5pp lift in conversion" but "can I detect $\varepsilon = -1$ vs. $-2$ given my expected redemption rates." That translates to much larger sample sizes than marketing rules of thumb suggest. Run the calculation before you launch.

Statistical power and business power are different. A tight $\hat\varepsilon = -0.8 \pm 0.05$ may not move the pricing decision if revenue is flat in that range; a noisy $\hat\varepsilon = -2 \pm 0.6$ may flip the sign of the recommendation. Decide which range of $\varepsilon$ would change what RetailCo does, and design to that.

Who signs off: pricing, finance, marketing, legal, brand. Pricing owns the model, finance owns the margin hit, marketing owns the slot, legal because differential pricing is regulated in many jurisdictions even via coupons, brand because deep discounts move long-term perceived value. Treat the first experiment as a pilot, get all five signatures, and bank the political capital for a *program* rather than a one-shot.

## Key references

- [Estimating Demand via Experiments via repeated 2SLS — Knöpfli (Under the Null) 2024](https://www.underthenull.com/p/estimating-demand-via-experiments) — The post that motivates this chapter. Goes deeper on the iterative 2SLS construction for discrete choice and gives a clean worked simulation.
- [Imbens, G., Angrist, J. (1994). Identification and estimation of local average treatment effects. Econometrica.](https://www.jstor.org/stable/2951620) — The LATE result. Read once; the intuition stays with you for life.
- [Angrist, J., Krueger, A. (2001). Instrumental variables and the search for identification. J. Econ. Perspectives.](https://www.aeaweb.org/articles?id=10.1257/jep.15.4.69) — Practitioner-flavored overview of when IV works and when it doesn't.
- [Athey, S., Tibshirani, J., Wager, S. (2019). Generalized random forests. Annals of Statistics.](https://projecteuclid.org/euclid.aos/1547197251) — Modern machine-learning treatment of IV with heterogeneous effects. Use when you want elasticity by customer segment (→ Ch. 7).
- [Hartford, J., Lewis, G., Leyton-Brown, K., Taddy, M. (2017). Deep IV. ICML.](https://proceedings.mlr.press/v70/hartford17a.html) — Neural-network IV when the first or second stage is genuinely nonlinear. Mostly overkill for single-SKU coupon experiments; useful when you have many products and rich features.
- [linearmodels documentation — IV2SLS](https://bashtage.github.io/linearmodels/iv/iv/linearmodels.iv.model.IV2SLS.html) — The Python implementation used above.
- [Bajari, P., Burdick, B., Imbens, G., et al. (2023). Experimental design in marketplaces. NBER WP.](https://www.nber.org/papers/w31329) — Practitioner-relevant treatment of experimentation cost, power, and interference in commercial settings.

[^1]: Bigger practitioner aside: the legal/optical reason firms can't randomize price is the same reason coupons are everywhere. Coupons let you price-discriminate while maintaining the fiction of one list price. Your econometrics gets to free-ride on the marketing department's regulatory workaround.

[^2]: Stefan Knöpfli's post (linked below) is the cleanest write-up of this idea I've found in the practitioner literature. The academic version is more general but harder to lift into production code; the post lifts it.

[^3]: There is a small cottage industry of papers extending IV to flexible ML second stages — Deep IV (Hartford et al.), generalized random forests (Athey, Tibshirani, Wager), DML-IV. They mostly matter when you want *heterogeneous* elasticities (→ Ch. 7). For a single average elasticity on a single SKU, plain 2SLS plus a thoughtfully designed experiment beats them.

# 8. Dynamic Pricing — Bandits, RL, and Online Learning

## The job you've been handed

RetailCo's apparel team has 80,000 units of summer linen sitting in regional warehouses, with twelve weeks until they become dead inventory. The pricing director has been to a conference, watched a talk on reinforcement learning for revenue management, and walked into the Monday meeting saying, "We should be markdown-pricing this with RL." Someone has already booked an engineer to spin up Ray RLlib.

Your job is to translate that into something that will actually work in twelve weeks, on a category your firm has roughly one shot at per season, on a stack that does not currently support real-time price updates at the SKU level. You will end up with a markdown schedule, a learning loop on top of it, and a memo about why the full RL agent is on the roadmap for next season rather than this one.

This chapter is a map for that conversation. The honest version: most successful "dynamic pricing" deployments in industry are rule-based with a learned correction term, and the closer you get to full RL the more failure modes you import. The map below is roughly in increasing order of ambition and risk.

## When dynamic pricing actually makes sense

Three features push you into the dynamic regime, and the absence of all three pushes you back to the static methods of earlier chapters.

**Perishability.** Inventory has a hard end-of-life and unsold units are worth zero (or negative — disposal cost). Airline seats, hotel rooms, event tickets, fresh produce, end-of-season apparel. The cost of *not* re-pricing accumulates mechanically; the cost of being wrong is bounded by the inventory at stake. This is the canonical case.

**Thick-tail demand or fast variation.** Demand changes faster than your usual quarterly planning cycle — weather, viral product moments, competitor moves, holiday windows. The value of reacting within a day is larger than the cost of operating a pipeline that *can* react within a day.

**Operational support for frequent re-pricing.** You can actually change the displayed price without a five-person approval chain. This sounds trivial. It is not. Most large retailers cannot.

If you have all three, you are in the world of this chapter. If you have only the third, you probably want the methods of Ch. 7 (personalized offers at a slow-moving list price) rather than dynamic pricing. If you have none, the question is wrong — go back to Ch. 2.

A blunter cut: if your re-pricing cadence is slower than weekly and your inventory is non-perishable, dynamic pricing as a discipline is mostly cargo-culted from airline revenue management and you should stop reading.

## Core idea: prices are actions, revenue is reward, exploration costs money

At time $t$ you choose a price $A_t$ from some set of admissible actions $\mathcal{A}$ (a discrete markdown ladder, or a continuous range). The world returns a reward $R_t$ — revenue, contribution margin, units sold, take whichever you actually want to maximize. You may also observe a context $x_t$ (day of week, weather, days-to-end-of-season, inventory level, customer features in the personalized case). You then choose $A_{t+1}$, and so on.

That is the entire setup. The pricing literature has spent forty years filling in two questions: what should the policy $\pi(x_t) \to A_t$ look like, and how do you *learn* it from your own price changes without losing more money in exploration than you gain in optimization.

The thing the textbook bandit literature understates for pricing: **a bad price is not a missed sample, it is real revenue lost.** In the classic multi-armed bandit framing, exploration is "free" up to the regret bound — you pull a sub-optimal arm, you get a slightly lower reward, you learn. In pricing, "slightly lower reward" can mean a quarter's margin. The exploration budget is set by finance, not by an academic regret bound. We will return to this.

## Method 1: vanilla bandits — Thompson sampling and UCB

The simplest version. Discretize price into $K$ arms (e.g. $K = 5$ markdown depths: 0%, 10%, 20%, 30%, 40%). At each time step, pull an arm, observe reward, update a posterior over expected reward per arm. Pull arms in proportion to the probability they are optimal (Thompson sampling) or in proportion to an optimistic upper bound on their reward (UCB).

For pricing the reward model is rarely Bernoulli. A workable parameterization at the customer level: model the purchase probability per arm as a Beta-Bernoulli, then multiply by the price to get expected revenue per impression. Thompson sampling becomes:

```python
import numpy as np
# K arms, depths d_k. Beta(α_k, β_k) on purchase prob per arm.
alpha = np.ones(K); beta = np.ones(K)
prices = list_price * (1 - depths)
for t in range(T):
    theta_t = np.random.beta(alpha, beta)          # sampled purchase probs
    expected_rev = prices * theta_t
    a = np.argmax(expected_rev)                     # pull arm a
    r = observe_purchase(arm=a)                     # 0 or 1
    alpha[a] += r; beta[a] += 1 - r
```

When is this enough? When you have a *lot* of impressions per arm per re-pricing cycle (so noise in the posterior shrinks fast), a *short* horizon (so non-stationarity doesn't bite), and *no* context worth using. RetailCo's flash-sale homepage banner, where every customer sees the same price for a few hours and millions of impressions arrive per day, is a fit. The end-of-season linen, where you re-price weekly and have a couple thousand units, is not — the per-arm posterior never tightens.

There is a more fundamental problem the bandit textbook glosses over: **i.i.d. rewards.** Thompson sampling and UCB assume that pulling arm $k$ today gives a reward drawn from the same distribution as pulling arm $k$ tomorrow. In pricing this is false almost by definition. Customers who saw the 20% price yesterday remember it. Run a 0% price today and they wait. The reference-price effect is the single biggest assumption-killer for off-the-shelf bandits in pricing, and we'll give it its own subsection below.

## Method 2: contextual bandits

Now $x_t$ matters. Different customers have different elasticities (→ Ch. 7), different days have different demand, different days-to-end-of-season change the optimal markdown. The bandit becomes contextual: learn a policy $\pi(x_t) \to A_t$ rather than a single arm.

The standard workhorses are LinUCB (assume reward is linear in features, maintain a confidence set on the linear coefficients, act optimistically) and contextual Thompson sampling (same, but sample from the posterior over coefficients and act greedily). For pricing, the reward model for arm $k$ at context $x_t$ is typically

$$ R_t \mid A_t = k, x_t \sim \text{Bernoulli}(\sigma(\beta_k^\top x_t)) \cdot p_k, $$

where $\sigma$ is the logistic, $\beta_k$ is a per-arm coefficient vector, and $p_k$ is the price under arm $k$. You maintain a posterior over each $\beta_k$, sample it each round, and act greedily on expected revenue.

The bridge from Ch. 7 is direct. A contextual bandit is *doing CATE online*. The conditional average treatment effect of arm $k$ versus arm 0, as a function of $x$, is exactly what the bandit is estimating — it just also has to decide what to do with the estimate, and gets to update it as new data flows in. If Ch. 7 gave you a heterogeneous elasticity model $\tau(x)$ from a finished experiment, a contextual bandit is what you get if you keep that experiment running forever and let the assignment depend on $\tau$. The relationship to policy learning is similarly direct: offline policy learning (the doubly-robust policy estimators in `econml`) gives you a fixed $\pi(x)$ from a fixed dataset; a contextual bandit gives you the same object updated continuously.

`vowpalwabbit` is the practitioner's tool of choice when the action space is small and you want this in production today. The `contextualbandits` package (Cortes) is friendlier if you live in Python and want to compose with a sklearn-style model. The shape:

```python
from contextualbandits.online import BootstrappedTS
from sklearn.linear_model import LogisticRegression
# 5 markdown depths as arms; context is customer + inventory + season features
policy = BootstrappedTS(base_algorithm=LogisticRegression(), nchoices=K, beta_prior="auto")
for batch in weekly_batches():
    X, A, R = batch.context, batch.action, batch.reward
    policy.partial_fit(X, A, R)            # update from last week
    A_new = policy.predict(batch.next_context)   # this week's prices
```

Two production realities. First, **batched updates beat per-impression updates** in most retail settings — your stack can absorb a weekly re-fit, not a real-time policy server, and the regret cost of batching is small unless the horizon is days. Second, the **base learner matters more than the exploration scheme.** A well-calibrated logistic per arm with epsilon-greedy will outperform a beautiful Thompson sampler whose base learner is mis-specified. Tune the model before you tune the exploration.

## Method 3: feature-based dynamic pricing — Cohen-Lobel-Paes-Leme

Bandits treat each arm as opaque. Feature-based dynamic pricing imposes structure: the demand model is a parametric function of price and features, and the algorithm learns the parameters online. This is the structural-economics flavor of online pricing — closer in spirit to Ch. 5 than to Ch. 7.

Cohen, Lobel, and Paes Leme (2020) is the cleanest treatment.[^1] Their setup: customers arrive with feature vectors $x_t$, you post a price $p_t$, they buy iff their willingness-to-pay $v_t = \theta^\top x_t + \eta_t$ exceeds the price. You don't know $\theta$. The algorithm — they call it "PolicyGradient" but it is closer to a confidence-bound construction over $\theta$ — achieves regret of order $\sqrt{T}$ in the binary feedback setting, $\log^2 T$ when the noise is known and well-behaved. Both bounds are dimension-dependent in a way that makes the method practical for tens of features and infeasible for thousands.

Why prefer this over LinUCB? Two reasons. First, regret bounds *in price space* are tighter than reward-space bounds because the structural model ties prices and rewards together — you don't waste samples on combinations that the model already rules out. Second, the parameters $\theta$ are interpretable as a demand model; you can sanity-check them, regularize them, transfer them across products. The LinUCB coefficients on per-arm logistic models don't compose like that.

Why this isn't a free lunch: the parametric assumption is doing real work. If demand is non-linear, or if there are non-monotonicities (a price *increase* that signals quality and raises demand), the structural method's regret guarantees go away and you do worse than a non-parametric bandit. For end-of-season apparel where demand is plausibly log-linear in price and roughly stationary within a markdown phase, it is a good fit. For a luxury launch where the price *is* part of the product, it is the wrong tool.

The Cohen et al. line of work — and the broader operations-research literature on online pricing with regret bounds (Besbes-Zeevi, Broder-Rusmevichientong, Keskin-Zeevi) — is where the rigorous theoretical results live. In industry the methods rarely run off-the-shelf, but the regret-bound thinking is useful as a calibration check: if your shipped pricing algorithm has empirical regret much worse than $\sqrt{T}$, you have a bug or a misspecification, not a "different problem."

## Method 4: offline RL with logged pricing data

A different problem entirely. You don't have the ability to explore freely — finance has told you exploration costs are capped at a few percent of margin, or legal has told you you can't change price more than once a quarter. But you have *years* of historical price changes, sales, and contexts logged. Can you learn a policy from the logs?

The honest answer is "with extreme care, and only for some questions." Offline RL is the right name for what you're doing, and it is one of the most active and most over-hyped subfields of RL right now. The Levine et al. (2020) survey[^2] is the standard reference; Conservative Q-Learning (CQL, Kumar et al. 2020) and Implicit Q-Learning (IQL, Kostrikov et al. 2021) are the methods that show up in production most often.

The core difficulty is **distributional shift.** Your logs were generated by some old policy $\pi_b$ — the firm's previous pricing rules, plus all the manager overrides, plus seasonal heuristics. Any new policy $\pi_{\text{new}}$ that *differs* from $\pi_b$ is querying state-action pairs the data doesn't cover well. Naive value-function methods (fitted Q iteration, DQN-style) bootstrap their own predictions in regions of the action space they've never seen, and the predictions diverge — Q-values explode, the policy recommends absurd prices, you ship a $\$1$ price on a $\$200$ product. CQL handles this by penalizing Q-values for unseen actions; IQL by never bootstrapping through an explicit max over actions. Both work to a point.

The "to a point" is the rub. Counterfactual evaluation — telling whether your offline-learned policy is actually better than the logging policy *before* you ship it — is a research problem with no clean industrial answer. Off-policy evaluation methods (importance sampling, doubly robust estimators, FQE) have high variance when the proposed policy is far from the logging policy, which is exactly the case where you care most. You end up shipping with a small live A/B to compare offline-learned against incumbent (→ Ch. 12), which leaks back into the methods of Ch. 2.

Where offline RL works in pricing: short-horizon revenue management (cruise lines, hotels with long histories), markdown sequencing where the action space is small and the logging policy already explored most of it, and feature-rich personalized pricing where the off-policy estimator can lean on a strong reward model. Where it doesn't: high-dimensional action spaces, rare-event rewards (luxury, B2B), and any setting where the data was generated by a small number of humans applying private information.

## Method 5: inverse RL / imitation

The mirror image. You have a human pricing manager whose decisions you'd like to learn — perhaps to scale them to more SKUs, perhaps to write down a rule for audit. Inverse reinforcement learning (Ng-Russell 2000; Ziebart's maximum-entropy IRL) infers a reward function that makes the observed behavior optimal, from which you can derive a policy.

Less common in pricing than the methods above for a simple reason: the human is rarely behaving optimally with respect to a single reward, and the reward you'd want to infer (margin under a constraint set) is observable directly. You almost always do better with **behavior cloning** — supervised learning that maps context to the price the human would set — and using the cloned model as a default with hard-coded overrides for the constraint set. Cloning is just classification; you can ship it without inventing a new RL paper.

The one place IRL earns its keep is when there are *multiple* expert managers with consistent disagreements, and you want to characterize the disagreement as different latent reward functions. Useful for organizational analysis, less useful as a price-setter.

## Method 6: sim-to-real

You have a structural demand model from Ch. 5 — an estimated BLP, a discrete-choice model, or a hierarchical Bayesian elasticity model. Could you pretrain a pricing policy *in the simulator* using full RL, then transfer it to production?

Yes, sometimes. The pattern: instantiate the demand model with calibrated parameters, draw customer arrivals from a Poisson process matched to historical traffic, let an RL agent play the pricing game against the simulator for millions of episodes, ship the resulting policy with a small online correction. This is how a lot of pricing teams that "use RL" actually use it — full RL in sim, conservative fine-tuning live.

Two things to be honest about. First, the policy you learn is *only as good as the simulator*. If the structural model has a bias in the price elasticity (and it does — see Ch. 4, 5, and the whole equilibrium-extrapolation discussion in Ch. 1), the RL agent will exploit that bias ruthlessly, because exploiting model bias is what RL does. A simulator that underestimates how much customers walk away at high prices will produce a policy that loves high prices. You discover this in production. The correction is to *not* trust the sim-trained policy as a final answer; use it as a prior, with online learning on top.

Second, the methods that work for sim-to-real in robotics (domain randomization, dynamics randomization, adversarial perturbations) port partially to pricing. Randomize the elasticity distribution within reasonable bounds during sim training; the resulting policy is more robust to model misspecification. The cost is some performance against the calibrated point estimate. The trade is usually worth it.

When this approach pays off: launching dynamic pricing on a new category where you have a structural model from a related category, or designing a policy class (the *shape* of the markdown curve) that you'll then calibrate with a few weeks of live data. When it doesn't: any setting where you don't trust the structural model's elasticity within a factor of two.

## What goes wrong

The bandit and RL literatures will sell you regret bounds. The newspapers will sell you the failure modes. Both are real, and a pricing data scientist who hasn't internalized the failure modes will produce something the comms team has to apologize for.

**Algorithmic price wars and tacit collusion.** Calvano, Calzolari, Denicolò, and Pastorello (2020, AER)[^3] is the paper to read. They train Q-learning agents to price against each other in a Bertrand duopoly. With no communication, no shared reward, and no explicit coordination, the agents reliably learn to sustain prices *above* the Nash equilibrium — they learn to collude. The mechanism is implicit punishment: when one agent undercuts, the other retaliates by also undercutting for a while, and the value functions encode this retaliation, so neither agent finds it profitable to deviate. This is tacit collusion learned by gradient descent, and it is illegal in most jurisdictions even when no human explicitly programmed it. If you are shipping a pricing algorithm in a market with a small number of algorithmic pricers (online marketplaces with a few large sellers per product, ride-hailing in a city), you should be reading this paper and talking to legal *before* deployment, not after.

This is not a theoretical concern. The literature now includes empirical studies finding price-correlation patterns consistent with algorithmic collusion in German gasoline retail (Assad et al. 2024) and Amazon Marketplace third-party sellers (Chen et al. 2016). The methods you ship under "dynamic pricing" can produce industry-wide collusive equilibria as an emergent property even if every individual firm is just trying to maximize its own revenue. Calvano et al. underrate this in the abstract and oversell it everywhere else, which is the right call — it is genuinely the most important result in the field for industrial application.

**Fairness blowups.** The canonical example is Uber's surge pricing during the 2017 London Bridge attack — algorithmically correct, fares spiked because demand spiked, optically catastrophic. Ride-hailing studies (Stiglic et al., Pandey et al.) have documented systematic racial and geographic disparities in surge pricing exposure. The dynamic pricing literature did not predict any of this; the bandit objective doesn't have a fairness term. If your reward function is revenue and your context includes neighborhood or customer demographics, your policy will price-discriminate along those lines whether you want it to or not. The mitigation is to *exclude* sensitive features from the context, audit the realized prices against a fairness criterion, and have an emergency override for events that are about to make the news.

**Reference price effects.** Mentioned above; coming back to it because it is the big one. Customers anchor on prices they have recently seen. Run a deep markdown on Tuesday, and demand at Wednesday's normal price drops below what it would have been if Tuesday had never happened. This breaks the i.i.d. assumption that almost every bandit and contextual-bandit method relies on. The reward for arm $k$ today is a function of which arms were pulled yesterday — the environment is non-stationary, and worse, the non-stationarity is *induced by the policy itself*. The structural pricing literature (Popescu-Wu 2007; Nasiry-Popescu 2011) has models that handle this; the bandit literature mostly doesn't. Practically: if reference effects matter (apparel, electronics, anything with public price history), do not run a vanilla bandit. Either model the reference price as part of the state (which turns the problem into RL proper, with the attendant offline-RL difficulties), or constrain the policy to a slow-moving smooth markdown curve and learn only the parameters of the curve.

**Cold start and the cost of exploration.** Mentioned in the core idea. Restate: a regret bound that says "you'll lose at most $O(\sqrt{T})$" is not a budget. Finance gives you a budget. The first few weeks of a bandit's life — when posteriors are wide and exploration is heavy — are the most expensive. Many a pilot has been killed in that window by a CFO who doesn't see the asymptotic regret line, only this quarter's P&L. Two mitigations. First, **seed the prior** with whatever you have — a single offline experiment from Ch. 2, a structural elasticity from Ch. 5, a manager's prior beliefs — so the bandit doesn't start uniform. Second, **cap the exploration** to a fraction of traffic explicitly, treating the rest as exploit-only with the current best policy. Hybrid designs (1% exploration / 99% exploit) buy political capital cheaply.

**Distributional shift in offline RL.** Restated for emphasis: a learned policy that recommends prices the logging data doesn't cover will recommend nonsense, and you will not detect this from off-policy evaluation alone. Always ship offline-learned policies behind a live A/B against the incumbent, and tilt the A/B small until you've seen real reward data.

## Worked example: RetailCo end-of-season linen markdowns

Back to the 80,000 units of linen.

The category has twelve weekly re-pricing opportunities. Inventory by region varies by a factor of three. Demand has known seasonality (week-of-year matters), known weather sensitivity (linen + heatwave is a real signal), and a hard end-of-season at week 12 where surplus moves to outlet at $4 per unit. Margin at list is $30 per unit; at 40% off, $10 per unit.

The pricing director wants RL. You deliver a contextual bandit with a markdown ladder and a learned correction term over a hand-designed markdown schedule.

The setup. Action space: $\mathcal{A} = \{0\%, 10\%, 20\%, 30\%, 40\%\}$ markdown depth, applied at the regional warehouse × week-of-season level. Context $x_t$: weeks remaining, regional inventory ratio (units / forecasted demand), regional weather forecast, week-of-year, prior week's redemption rate. Reward $R_t$: regional margin minus a holding cost proportional to remaining inventory at week 12.

The policy. A contextual Thompson sampler with one logistic-regression base learner per arm, modeling per-unit purchase probability as a function of $x_t$. Expected reward per arm is `price * P(purchase | x_t, arm)`. Posterior sampled weekly; same arm applied for the whole week at the regional level (no within-week re-pricing — RetailCo's pricing stack updates Mondays).

The prior. Seeded from last season's logged data using a Bayesian logistic per arm, with the coefficients shrunk toward a structural model fit at the category level (→ Ch. 5). This gets the bandit out of the cold-start zone — it starts with reasonable confidence on the shallow arms (which the firm uses every season) and wider confidence on the deep arms (40% off is rare in early weeks).

The guardrails. (i) The markdown is monotone in week — the policy is constrained to never *raise* the displayed price within a season. This kills reference-price effects in the worst direction. (ii) Maximum delta week-over-week is one ladder step (10pp). (iii) A floor: if regional inventory ratio is below a threshold, the policy is locked at 0% — no markdown when stock is already moving. (iv) An exploration cap: in any week, no more than two regions are running an arm the posterior would not have chosen greedily. This is the bandit's exploration budget, set by finance.

The fallback. The hand-designed markdown schedule (the firm's existing rule: 0%, 0%, 0%, 10%, 10%, 20%, 20%, 30%, 30%, 40%, 40%, 40%) runs in parallel as a holdout in two regions. After season end, the bandit's regions are compared to the holdout's. This is the validation that ties back to Ch. 12.

Result (illustrative). The bandit-driven regions hit higher end-of-season margin in eight of ten regions, with the two losses concentrated in regions where a heatwave failed to materialize and the bandit had over-shrunk markdowns in response to early-season heat. End-of-season unsold inventory is 18% lower in bandit regions. The pricing director is happy. The CFO has approved a deeper exploration budget for next season.

What the bandit *didn't* do: replace the markdown schedule. It learned a correction on top of it. The hand-designed schedule encodes years of category knowledge about reference effects, customer expectations, and operational constraints. The bandit's job was to flex within those constraints based on inventory and weather, and it did that. The framing — *learned correction on top of a rule* — is the framing that has shipped most successfully across industry, and it is what we'd hand the engineer with the Ray RLlib branch open before they wire up a PPO agent.

## Practitioner reality

To make the point one more time, because it is the most useful thing in the chapter: most "dynamic pricing" deployments in industry are rule-based with a learned correction term, not full RL. The reasons are not laziness. They are:

- The cost of exploration is real and is set by finance, not by an asymptotic bound.
- The i.i.d. assumption that bandits rely on is broken by reference price effects, and patching it pushes you into RL where the offline data problem is unsolved.
- Counterfactual evaluation of a learned policy is a research problem, and you'll ship behind a live A/B anyway (→ Ch. 12).
- The legal and reputational risk of algorithmic collusion and fairness blowups grows with the autonomy of the policy.

The methods in this chapter are real and useful. They get used most often as components — a contextual bandit on top of a rule, a sim-trained prior on a small live correction, an offline-RL policy proposed and then re-validated online — and rarely as the whole stack. If you walk out of this chapter with one number: in the median successful deployment, the share of the policy that is "rule" is 70-90%, and the share that is "learned" is 10-30%. The press releases reverse the proportions.

The chapter is not over until you've also re-read the Calvano paper. Whatever you ship, if there are other algorithmic pricers in your market, your innocent revenue-maximizing agent can land in a collusive equilibrium without anyone in your firm noticing. Audit for it.

## Key references

- [Calvano, E., Calzolari, G., Denicolò, V., Pastorello, S. (2020). Artificial intelligence, algorithms, and collusion. American Economic Review.](https://www.aeaweb.org/articles?id=10.1257/aer.20190623) — The collusion paper. Read it.
- [Cohen, M., Lobel, I., Paes Leme, R. (2020). Feature-based dynamic pricing. Management Science.](https://pubsonline.informs.org/doi/10.1287/mnsc.2019.3485) — The cleanest treatment of structural online pricing with regret bounds.
- [Levine, S., Kumar, A., Tucker, G., Fu, J. (2020). Offline reinforcement learning: tutorial, review, and perspectives. arXiv:2005.01643.](https://arxiv.org/abs/2005.01643) — The standard reference for the offline RL difficulty and the methods that address it.
- [Kumar, A., Zhou, A., Tucker, G., Levine, S. (2020). Conservative Q-Learning for offline RL. NeurIPS.](https://proceedings.neurips.cc/paper/2020/hash/0d2b2061826a5df3221116a5085a6052-Abstract.html) — CQL, the offline-RL method most commonly used in pricing.
- [Russo, D., Van Roy, B., Kazerouni, A., Osband, I., Wen, Z. (2018). A tutorial on Thompson sampling. Foundations and Trends in Machine Learning.](https://arxiv.org/abs/1707.02038) — Practitioner-friendly Thompson sampling reference.
- [den Boer, A. (2015). Dynamic pricing and learning: historical origins, current research, and new directions. Surveys in Operations Research and Management Science.](https://www.sciencedirect.com/science/article/abs/pii/S1876735415000021) — Survey of the operations-research line of work, complementary to the bandit/RL line.
- [Assad, S., Clark, R., Ershov, D., Xu, L. (2024). Algorithmic pricing and competition: empirical evidence from the German retail gasoline market. Journal of Political Economy.](https://www.journals.uchicago.edu/doi/10.1086/726906) — Empirical evidence that the Calvano result shows up in real markets.
- [vowpalwabbit contextual bandit documentation](https://vowpalwabbit.org/docs/vowpal_wabbit/python/latest/tutorials/python_Contextual_bandits_and_Vowpal_Wabbit.html) — The production tool when the action space is small and you want this shipped today.

[^1]: The paper is denser than it needs to be; the practitioner take-away is the regret bound and the construction, not the proofs. Skim sections 1-3, read the algorithm, skip the proofs unless you're writing a thesis.

[^2]: The Levine survey is the most-cited single document in offline RL, and it is honest about what does and does not work. Section 5 on distributional shift is the one to internalize if you read nothing else.

[^3]: The Calvano paper is not light reading; the model is a stylized Bertrand duopoly and the agents are tabular Q-learners, which lets critics dismiss it as a toy. Read the follow-up empirical work (Assad et al., Chen et al.) before deciding it's a toy.

# Pricing Econometrics for Practitioners

A high-ROI, cutting-edge field guide to estimating demand and setting prices when the textbook assumptions fail.

This is not a survey. It is a working playbook for the data scientist or economist who has been asked, "what's our price elasticity?" and needs to give an answer that won't blow up in production.

## Audience

You have a stats or econ background, you've heard of 2SLS and probably implemented a regression, and you're being asked to make pricing decisions worth real money. You want the method that gives the highest signal per hour of work, not a 600-page textbook.

## How to read this

Chapters are roughly ordered by the questions you hit on the job:

1. Why does pricing break standard regression in the first place?
2. What do I do if I *can* run experiments?
3. What do I do if I *can't*?
4. How do I know if my answer is real?
5. How do I turn an estimate into a price?

Each chapter is self-contained — read out of order if you have a fire to put out. Cross-references use `(→ Ch. N)`.

## Running example

Most chapters use the same scenario for continuity: **a mid-sized online retailer pricing a catalog of differentiated SKUs**, with the ability to run coupon campaigns, geographic price tests, and personalized offers. Where another setting is more natural (subscription pricing, two-sided marketplaces, B2B contracts), we say so.

## Table of contents

1. [The Pricing Problem — Why Generic Causal Inference Isn't Enough](chapters/01-the-pricing-problem.md)
2. [Experiments as Instrument Factories](chapters/02-experiments-as-instruments.md)
3. [When You Have No Instruments](chapters/03-no-instruments.md)
4. [Weak Instruments — Diagnosing and Surviving](chapters/04-weak-instruments.md)
5. [Demand Systems at Scale (BLP, PyBLP, and Modern Extensions)](chapters/05-demand-systems-at-scale.md)
6. [Geo Experiments & Synthetic Control for Price Tests](chapters/06-geo-experiments.md)
7. [Heterogeneous Elasticity & Personalized Pricing](chapters/07-heterogeneous-elasticity.md)
8. [Dynamic Pricing — Bandits, RL, and Online Learning](chapters/08-dynamic-pricing.md)
9. [Cross-Price Effects, Cannibalization, and Portfolio Pricing](chapters/09-cross-price-portfolio.md)
10. [Structural Breaks, Regime Shifts, and Inflation](chapters/10-regime-shifts.md)
11. [From Estimate to Price — Decision Under Uncertainty](chapters/11-decision-under-uncertainty.md)
12. [Validation, Backtesting, and Closing the Loop](chapters/12-validation-loop.md)

## Notation

We try to use one consistent set of symbols across chapters:

- `p` — price (scalar) or price vector for multi-product cases
- `q` — quantity demanded
- `ε` — own-price elasticity of demand (`ε = ∂log q / ∂log p`)
- `z` — instrument
- `x` — controls / features
- `τ(x)` — heterogeneous treatment effect (conditional on features)
- `θ` — structural parameters (demand model)

## Status

Draft v0.1. Contributions and pushback welcome — open an issue if you find a method we should add, a result we got wrong, or a place the practitioner advice diverges from your experience.

# Style guide

Conventions for chapter authors (human or agentic).

## Voice

- Practitioner-first. Every method should answer "when would I use this, and what's the cost of getting it wrong?"
- Terse. Cut a sentence if the chapter survives without it.
- Honest about limits. If a method is fashionable but doesn't work in practice, say so.
- No bullet padding. Bullets only when the structure is genuinely a list.

## Structure per chapter

Each chapter should roughly follow:

1. **Hook / problem.** A 2-3 sentence setup of the specific practitioner pain.
2. **Core idea.** The intuition in plain language before any math.
3. **Method(s).** With at most light math and a code/pseudocode sketch.
4. **What goes wrong.** Failure modes, diagnostics, when *not* to use it.
5. **Worked example.** Tied to the running retail SKU scenario when possible.
6. **Key references.** 3-7 links — landmark paper, recent extension, software.

Target length: 1500–2500 words. Some chapters will run longer (Ch 5, 8). That's fine if every paragraph earns its place.

## Math

- Inline LaTeX with single dollars: `$\varepsilon$`. Display math with double dollars.
- Define every symbol on first use within a chapter.
- Prefer notation in [README.md](README.md). Deviate only when a field's standard notation would confuse readers more than help.

## Code

- Python by default. Show the *shape* of the call, not boilerplate.
- Prefer `pyblp`, `econml`, `doubleml`, `linearmodels`, `causalml` — name the library.
- Pseudocode is fine when a real library doesn't exist or would distract.

## Cross-references

- `(→ Ch. 4)` for forward/backward refs.
- Don't repeat content across chapters — link instead.

## Running example

A mid-sized online retailer ("RetailCo") with:
- ~10K SKUs across electronics, apparel, home goods
- Coupon/promotion infrastructure (can randomize at customer level)
- Geo capability (can price differently by region, with friction)
- Customer features (purchase history, channel, demographics where legal)
- Some perishables (margin-sensitive markdowns)
- Visible competitors in some categories, monopoly in others

Use this scenario when illustrating methods. Deviate only when the scenario doesn't naturally support the method (e.g., dynamic auction pricing for ads).

## References

Format:
```
- [Title — Author Year](url)
```

Mix: one foundational paper, one recent (post-2020) extension, one practitioner-oriented post or library doc.

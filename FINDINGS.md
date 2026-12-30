# How often did sentiment change?

On 101 screened headlines, paraphrases changed sentiment labels more often than formatting alone in all four matched comparisons. FinBERT showed fewer paraphrase flips than VADER, but paired tests did not establish a model advantage. These are exploratory results pending human factual review.

| Model and edit | Paraphrase flips (95% CI) | Formatting flips | Extra flips, percentage points (95% CI) |
|---|---:|---:|---:|
| VADER neutral | 26/101 · 25.7% (17.8–34.7) | 0/101 | 25.7 (17.8–34.7) |
| VADER engagement | 29/101 · 28.7% (19.8–37.6) | 6/101 | 22.8 (12.9–32.7) |
| FinBERT neutral | 20/101 · 19.8% (12.9–27.7) | 10/101 | 9.9 (3.0–17.8) |
| FinBERT engagement | 19/101 · 18.8% (10.9–26.7) | 10/101 | 8.9 (1.0–16.8) |

The table uses the same 101 originals throughout. Extra flips are differences of paired proportions. Bootstrap intervals are marginal. The [full control](results/control/) includes 220 screened headlines from 260 attempted.

![Classification flip rates](results/paraphrase/flips.png)

## What the paired tests support

The only primary result surviving Holm adjustment across 13 tests was a **+0.069** mean VADER shift for neutral paraphrases (95% interval +0.030 to +0.110, adjusted p = 0.00975). Objective wording did not guarantee a neutral score. Mean absolute changes were 0.122 and 0.145 for VADER and 0.228 and 0.226 for FinBERT, neutral then engagement. Each model has its own scale.

The neutral and engagement model gaps were 5.9 and 9.9 percentage points (exact McNemar unadjusted p = 0.377 and 0.099, both adjusted p = 1). Neither model showed a reliable difference in flip rates between styles. A null result does not establish equivalence. See [effects](results/paraphrase/effects.csv) and [matched comparisons](results/paraphrase/matched.csv).

## Selection and sensitivity

Of 150 attempted pairs, 64 passed initially. Nine source failures were set aside. Rewriting 77 flagged pairs recovered 19 more, and targeting 36 unresolved pairs recovered 18. **49/150 (32.7%) were excluded**. Flags include literal numeric-format changes, style failures and AI-assessed discrepancies. This is an exclusion rate, not a verified factual error rate. The screening table counts problems in newly generated batches separately from the selected versions. Its semantic_flags column counts only the separate Groq judge. Additional AI concerns are in the private audit.

The final sample covered 57 ticker labels, 92 dates and six domains. Nasdaq and Benzinga supplied 87 of 101 URLs. The median word-edit fraction was 0.368 for neutral and 0.500 for engagement. Some accepted edits were modest. The engagement instruction did not measure actual audience response.

On the 64 first-pass pairs, VADER and FinBERT engagement flip rates were 34.4% and 23.4%. Including all 150, even rejected outputs, reduced the engagement gap to 8.7 points. Resampling by date gave a screened engagement gap interval of −1.0 to +21.2 points. Selection, correlated news and imperfect factual screening limit generalization. No stock returns or trading effects were measured.

## Review checklist

- [ ] Inspect private/paraphrase_review.csv for meaning, style and source quality, recording verdicts for both edits. Audit exclusions as well as passes.
- [ ] Verify attribution, proposal versus completion, month names, comparisons, numerical units and causal wording. Check ticker relevance and repeated events.
- [ ] Review the source rights and model terms before sharing any text or weights.
- [ ] Repeat the analysis on independently verified pairs before drawing broader conclusions. The free request allowance was exhausted during this run.

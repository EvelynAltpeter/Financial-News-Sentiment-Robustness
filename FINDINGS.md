# Paraphrasing changed sentiment labels more often than formatting

Among 106 headline pairs approved through AI-assisted human adjudication, paraphrasing increased flip rates by **9.4 to 27.4 percentage points** compared with formatting the same originals. All four paired comparisons survived Holm correction. The conclusion held for the 94 pairs that also passed automated screening.

| Model and rewrite | Paraphrase flips | Formatting flips | Extra percentage points (95% CI) | Adjusted p |
|---|---:|---:|---:|---:|
| VADER neutral | 29/106 (27.4%) | 0/106 | 27.4 (18.9 to 35.8) | <0.001 |
| VADER engagement | 32/106 (30.2%) | 6/106 | 24.5 (15.1 to 34.0) | <0.001 |
| FinBERT neutral | 23/106 (21.7%) | 13/106 | 9.4 (2.8 to 17.0) | 0.0255 |
| FinBERT engagement | 22/106 (20.8%) | 11/106 | 10.4 (2.8 to 17.9) | 0.0255 |

![Paired flip-rate differences and marginal 95% bootstrap intervals](results/matched.png)

## Which scores moved?

Neutral paraphrasing shifted VADER upward by **0.079** on average (95% CI 0.041 to 0.119, adjusted p = 0.0026). The shift was +0.066 in the joint sample (0.027 to 0.110, adjusted p = 0.0240). This was the only result surviving Holm correction in the original 13-test family in each sample. Ticker and date cluster intervals for the primary shift also excluded zero.

| Model and rewrite | Mean change (95% CI), 106 pairs | Mean absolute change | Flip rate, 94 joint pairs | Original automated rate, 101 pairs |
|---|---:|---:|---:|---:|
| VADER neutral | +0.079 (0.041 to 0.119) | 0.129 | 26.6% | 25.7% |
| VADER engagement | +0.021 (−0.024 to 0.069) | 0.146 | 30.9% | 28.7% |
| FinBERT neutral | +0.012 (−0.070 to 0.086) | 0.238 | 20.2% | 19.8% |
| FinBERT engagement | +0.016 (−0.064 to 0.090) | 0.239 | 19.1% | 18.8% |

FinBERT changed labels less frequently in both styles. Neither between-model comparison established a robustness advantage (adjusted p = 1 for each primary comparison). No between-style difference survived adjustment. The score scales differ, and small average shifts can conceal large changes in opposite directions.

## What changed after review?

The 150 reviewed IDs yielded 94 shared approvals, 12 human-only approvals, seven automated-only approvals and 37 without approval from either screen. Four human-only approvals had literal number or unit-format flags. Other disagreements involved attribution, intensity, causal wording and timing. Of the seven automated-only approvals, six had a failed verdict and one had an uncertain verdict. The CSV does not give reasons for the human decisions.

Four pairs had a pending or uncertain verdict, including two with a failure on the other style. All four stayed out of both new analyses. The [archived automated findings](AUTOMATED.md) retain the original 101 for historical comparison only.

## Limits

The review was AI-assisted human adjudication. Shared AI errors may remain. Selection, repeated events, six source domains and differing rewrite intensity limit generalization. The 94-pair check overlaps the primary sample. Style instructions do not establish reader engagement. These results concern model outputs only and say nothing about market returns.

See [primary tables](results/human/), [joint sensitivity](results/joint/), [screening disagreements](results/agreement.csv) and [methods](METHODS.md).

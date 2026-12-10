# FT-64 loss mask × temperature

The two existing adapters were evaluated on the same four studies, each with 100 survey prompts. The experiment reused the T=0 predictions and retried failed targeting fairness responses with a 24,576-token cap. T=0.7 used the same cap for targeting fairness and 16,384 elsewhere, with 2,400 completions across seeds 42, 43, and 44. The analyses use the intersection of scorable respondents per outcome across both adapters and all draws. The final privacy batch excluded nonnumeric responses that could not be scored.

## Within-group Pearson r

At T=0.7, each respondent’s three scores are averaged before calculating the correlation. Human and predicted scores are centered separately within treatment groups. Overall correlations are Fisher-z averages weighted by paired sample count. Hiring accounts for 40 of the 48 outcomes.

| Study | FT, T=0 | FT, T=0.7 | Answer-only, T=0 | Answer-only, T=0.7 |
|---|---:|---:|---:|---:|
| Overall | 0.0348 | 0.0652 | 0.1334 | 0.1250 |
| Hiring | 0.0098 | 0.0523 | 0.1062 | 0.1047 |
| Redistribution preferences | 0.1687 | 0.1883 | 0.3213 | 0.2850 |
| Privacy | 0.0962 | −0.0575 | −0.0047 | 0.0139 |
| Targeting fairness | 0.2319 | −0.0090 | 0.2618 | 0.1199 |

Answer-only has the higher overall point estimate at both temperatures. Its advantage over FT is 0.0986 at T=0 and 0.0599 at T=0.7 after averaging three draws. These are descriptive differences.

Single-draw within-group SD ratios rise from 0.475 to 0.801–0.856 for FT and from 0.441 to 0.851–0.886 for answer-only. After averaging three draws, the ratios are 0.497 and 0.556. The smaller ratios after averaging indicate that repeat-to-repeat variation accounts for part of the extra dispersion. Targeting fairness illustrates the tradeoff. Its three-draw correlation falls for both adapters, while single-draw SD ratios exceed 1.

Overall single-draw accuracy also falls at T=0.7 for both adapters. Averaging brings FT accuracy from 0.733 at T=0 to 0.732 and answer-only accuracy from 0.728 to 0.733. The accuracy metric is one minus absolute error divided by the outcome scale range.

[Summary by model and seed](comparison.csv) · [Outcome-level results and paired counts](outcomes.csv)

Run [run.sh](run.sh) from the repository root with both adapters available on the local endpoint. Then run `PYTHONPATH=. ../llm/envs/twin500/bin/python docs/twin500/2026-12-10-temperature/summarize.py`.

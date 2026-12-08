# Card Fraud Detection: What the Model Caught and Missed

**Data:** 6707 transactions from the test months (May and June 2026), 136 of them fraud. **All data is synthetic**, generated with fraud rules written by the author, so the results show how the method behaves, not how it would perform on real fraud. The model is a random forest trained on January to March, with its alert threshold chosen on April.

## 1. How did the model do?

| outcome | transactions |
|---|---|
| Caught fraud | 86 |
| Correct normal | 6528 |
| False alarm | 43 |
| Missed fraud | 50 |

Of everything the model flagged, 67% was really fraud (precision). It caught 63% of all fraud (recall) and missed 50 cases.

## 2. How good are the scores?

![Score distribution](figures/score_distribution.png)

Normal transactions pile up at low scores. Fraud is spread out, and fraud to the left of the dashed line is what the model misses.

## 3. When do the misses happen?

| month | recall | fraud cases |
|---|---|---|
| 2026-05 | 0.63 | 63 |
| 2026-06 | 0.63 | 73 |

![Fraud by hour](figures/fraud_by_hour.png)

## 4. What do missed frauds look like?

| outcome | night % | foreign % | online % | amount vs usual (x) | avg amount (R) |
|---|---|---|---|---|---|
| Caught fraud | 48 | 36 | 77 | 2.7 | 2944.7 |
| Missed fraud | 6 | 8 | 88 | 2.2 | 2320.2 |

![Amount vs usual](figures/amount_vs_usual.png)

A Wilcoxon rank-sum test on the amount relative to the customer's usual spend gives p = 0.57. That is not small, so the size of the amount does not separate caught fraud from missed fraud. What does separate them is time and country: 48% of caught fraud happened at night and 36% was foreign, compared with 6% and 8% of missed fraud.

## 5. Where do false alarms come from?

| merchant category | % of normal transactions flagged |
|---|---|
| electronics | 2.0 |
| online_services | 1.4 |
| travel | 0.9 |
| clothing | 0.3 |
| cash_withdrawal | 0.2 |
| fuel | 0.2 |
| restaurants | 0.2 |
| groceries | 0.0 |

## 6. What was the money impact?

| outcome | total rand |
|---|---|
| Caught fraud | 253241 |
| Missed fraud | 116010 |

By value, 69% of fraud rand was caught, compared with 63% of fraud cases caught.

## 7. Findings and recommendations

The text in this section is the author's reading of the results above.

1. The model beats a simple "flag amounts over R5,000" rule by a wide margin (see reports/metrics.json), but it still misses 37% of fraud.
2. Misses are not random. Missed fraud is mostly daytime and local (see section 4), so it looks like ordinary spending. This matches the fraud style change built into the data from May, although this file cannot prove that cause.
3. Recall was 0.63 in 2026-05 and 0.63 in 2026-06, so within the test period the model did not get worse over time. This file only holds the test months, so it cannot show how recall changed compared with earlier months.
4. Next steps if this were real: add merchant and device history features, retrain on a regular schedule, track recall monthly, and agree the alert threshold with the fraud team, because the balance between false alarms and missed fraud is a business decision.

## Limitations

- Synthetic data with rules written by the author, so real-world performance is unknown.
- Small test set (136 fraud cases), so percentages can move between data versions.
- One model and one threshold were analysed in depth.

*Analysis done in base R (no packages).*

# Supplementary chronological fairness optimization

Python 3.12.16, scikit-learn 1.8.0, pandas 2.3.3, NumPy 2.3.5.

The graded random-split models and thresholds remain untouched. Refit the selected Logistic configuration on the first 60% in chronological order; use the next 20% for calibration evaluation and threshold selection; score the last 20% with frozen choices. Calibration is trained with five stratified folds entirely inside the fit period. The same source dataset was previously used, so this is retrospective rather than fresh prospective validation.

Input SHA256: train.csv: 6562cc15e32b27fb224cf0a0f5969257d14c6c5bbd044721afbdfeaa6167a411, test.csv: 7efa4fba692c32f4277c14718c4eb686a9bb0ebaa07d390e413f9f4f007cdaed, restaurants.csv: 0432b576c294cd89caa7018bc4f3784f820fd14f60fe67dc12f1a5459f7b36bd

## Split

| period | orders | start | end | cancel_rate |
| --- | --- | --- | --- | --- |
| fit | 7176 | 2026-01-01 11:03:00 | 2026-03-13 19:18:00 | 0.064939 |
| validation | 2392 | 2026-03-13 19:19:00 | 2026-04-07 16:37:00 | 0.066890 |
| test | 2392 | 2026-04-07 16:50:00 | 2026-04-30 23:04:00 | 0.065635 |

## Calibration selection (validation only)

| method | val_AP | val_Brier |
| --- | --- | --- |
| none | 0.234452 | 0.057044 |
| sigmoid | 0.234779 | 0.056915 |
| isotonic | 0.232882 | 0.057351 |

## Selection rules

Cost = INR (120 FN + 15 FP) per 1,000 orders. Choose lowest validation Brier calibration then its lowest-cost threshold (ties lower threshold). Fairness candidate searches all three calibration methods and the 0.05-0.95 grid using one global threshold for every city.

Predeclared illustrative constraints: selection ratio >= 0.80, recall >= 0.551250 (90% of cost-only recall), flag share 0.01-0.301923 (cost-only share +0.10, capped at 50%), cost <= 6077.13 (110% of cost-only cost). Among feasible candidates choose minimum cost, then higher ratio, then method and lower threshold. If none meet target choose best ratio among utility-feasible candidates, never tune on test.

No feasible 0.80 candidate; best effort within utility constraints.

Utility-feasible candidates: 10; meeting 0.80: 0.

## Validation metrics

| variant | method | threshold | selection_ratio | parity_gap | opportunity_gap | FPR_gap | flag_share | recall | precision | cost | FP | FN |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Released-style refit | none | 0.100000 | 0.676550 | 0.065350 | 0.187888 | 0.060516 | 0.173913 | 0.537500 | 0.206731 | 5781.772575 | 330 | 74 |
| Validation cost-only | sigmoid | 0.090000 | 0.720115 | 0.064312 | 0.159938 | 0.058985 | 0.201923 | 0.612500 | 0.202899 | 5524.665552 | 385 | 62 |
| Fairness candidate | sigmoid | 0.070000 | 0.783040 | 0.065008 | 0.139130 | 0.061126 | 0.270067 | 0.675000 | 0.167183 | 5982.441472 | 538 | 52 |

## Later-period test metrics (no retuning)

| variant | method | AP | Brier | threshold | selection_ratio | parity_gap | opportunity_gap | FPR_gap | flag_share | recall | precision | cost | FP | FN | ratio_CI_low | ratio_CI_high |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Released-style refit | none | 0.237153 | 0.056203 | 0.100000 | 0.653083 | 0.082181 | 0.351213 | 0.079302 | 0.184365 | 0.547771 | 0.195011 | 5788.043478 | 355 | 71 | 0.469289 | 0.752665 |
| Validation cost-only | sigmoid | 0.237401 | 0.056051 | 0.090000 | 0.632272 | 0.100410 | 0.277139 | 0.093439 | 0.212793 | 0.579618 | 0.178782 | 5932.274247 | 418 | 66 | 0.475159 | 0.731927 |
| Fairness candidate | sigmoid | 0.237401 | 0.056051 | 0.070000 | 0.672717 | 0.111264 | 0.412681 | 0.106190 | 0.275502 | 0.662420 | 0.157815 | 6139.214047 | 555 | 53 | 0.532205 | 0.768920 |

Fairness candidate later-period selection ratio: 0.672717; target not met. This is a screen, not a guarantee of fairness.

## Test metrics by city

### Released-style refit

| city | orders | positives | flagged | selection | TPR | FPR | precision | FP | FN |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bengaluru | 486 | 31 | 85 | 0.174897 | 0.451613 | 0.156044 | 0.164706 | 71 | 17 |
| Delhi | 446 | 27 | 69 | 0.154709 | 0.407407 | 0.138425 | 0.159420 | 58 | 16 |
| Hyderabad | 438 | 34 | 69 | 0.157534 | 0.500000 | 0.128713 | 0.246377 | 52 | 17 |
| Mumbai | 553 | 29 | 131 | 0.236890 | 0.758621 | 0.208015 | 0.167939 | 109 | 7 |
| Pune | 469 | 36 | 87 | 0.185501 | 0.611111 | 0.150115 | 0.252874 | 65 | 14 |

### Validation cost-only

| city | orders | positives | flagged | selection | TPR | FPR | precision | FP | FN |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bengaluru | 486 | 31 | 100 | 0.205761 | 0.483871 | 0.186813 | 0.150000 | 85 | 16 |
| Delhi | 446 | 27 | 77 | 0.172646 | 0.481481 | 0.152745 | 0.168831 | 64 | 14 |
| Hyderabad | 438 | 34 | 81 | 0.184932 | 0.558824 | 0.153465 | 0.234568 | 62 | 15 |
| Mumbai | 553 | 29 | 151 | 0.273056 | 0.758621 | 0.246183 | 0.145695 | 129 | 7 |
| Pune | 469 | 36 | 100 | 0.213220 | 0.611111 | 0.180139 | 0.220000 | 78 | 14 |

### Fairness candidate

| city | orders | positives | flagged | selection | TPR | FPR | precision | FP | FN |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bengaluru | 486 | 31 | 136 | 0.279835 | 0.483871 | 0.265934 | 0.110294 | 121 | 16 |
| Delhi | 446 | 27 | 102 | 0.228700 | 0.555556 | 0.207637 | 0.147059 | 87 | 12 |
| Hyderabad | 438 | 34 | 106 | 0.242009 | 0.705882 | 0.202970 | 0.226415 | 82 | 10 |
| Mumbai | 553 | 29 | 188 | 0.339964 | 0.896552 | 0.309160 | 0.138298 | 162 | 3 |
| Pune | 469 | 36 | 127 | 0.270789 | 0.666667 | 0.237875 | 0.188976 | 103 | 12 |

Ratio = smallest / largest city flag rate; parity gap and opportunity gap are max minus min of flag rates and TPR respectively. Zero-denominator rates are undefined (NaN). The conditional bootstrap interval uses 1,000 within-city resamples of orders, fixed fitted model; it does not account for model fitting uncertainty or repeated customers.

City is a monitoring group, not proof of a legally protected attribute. Selection rate differences may reflect base-rate differences; review false positives, false negatives, human contact burden and the city sample sizes. Do not select a release merely to clear 0.80. The utility constraints are supplementary experimental choices, not assignment or legal standards. Confirm on newly collected future data and review with operations before promotion.

Released artifact hashes unchanged: PASS. No threshold or model overwritten. Full validation sweep saved in ignored logs/fairness_optimization.

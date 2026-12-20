# Cancellation risk · Logistic

Prioritise confirmation at order time. Never deny service automatically. Class weighting means scores are not calibrated probabilities.

Trained on 9568 synthetic orders from January–April 2026; evaluated on 2392 stratified holdout orders. The saved pipeline derives restaurant counts from training only. Preparation estimates and dispatch load must be available at checkout. No post-order outcomes are inputs.

At threshold 0.1: average precision 0.33599, precision 0.2166, recall 0.5987, cost INR 5292.64 per 1,000 orders.

| City      |   Orders |   Positives |   Selection |      TPR |      FPR |   Precision |
|:----------|---------:|------------:|------------:|---------:|---------:|------------:|
| Bengaluru |      518 |          33 |    0.187259 | 0.575758 | 0.160825 |    0.195876 |
| Delhi     |      450 |          25 |    0.151111 | 0.56     | 0.127059 |    0.205882 |
| Hyderabad |      426 |          29 |    0.178404 | 0.689655 | 0.141058 |    0.263158 |
| Mumbai    |      525 |          29 |    0.219048 | 0.655172 | 0.193548 |    0.165217 |
| Pune      |      473 |          41 |    0.164905 | 0.536585 | 0.12963  |    0.282051 |

Demographic parity gap 0.0679; equal opportunity gap 0.1531; selection ratio 0.6899 (flagged against 0.80).

Selection is lowest in Delhi and highest in Mumbai. With only 25–41 positives per city, a few errors can move recall substantially. Review false positives with local teams and trial a second human check before calls. This limits unnecessary contact but increases workload and may delay useful interventions.

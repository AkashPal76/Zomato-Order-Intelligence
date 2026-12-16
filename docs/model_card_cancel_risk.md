# Cancellation risk · XGBoost

Prioritise confirmation at order time. Never deny service automatically. Class weighting means scores are not calibrated probabilities.

Trained on 9568 synthetic orders from January–April 2026; evaluated on 2392 stratified holdout orders. The saved pipeline derives restaurant counts from training only. Preparation estimates and dispatch load must be available at checkout. No post-order outcomes are inputs.

At threshold 0.59: average precision 0.34107, precision 0.2300, recall 0.6051, cost INR 5104.52 per 1,000 orders.

| City      |   Orders |   Positives |   Selection |      TPR |      FPR |   Precision |
|:----------|---------:|------------:|------------:|---------:|---------:|------------:|
| Bengaluru |      518 |          33 |    0.177606 | 0.515152 | 0.154639 |    0.184783 |
| Delhi     |      450 |          25 |    0.153333 | 0.6      | 0.127059 |    0.217391 |
| Hyderabad |      426 |          29 |    0.173709 | 0.655172 | 0.138539 |    0.256757 |
| Mumbai    |      525 |          29 |    0.179048 | 0.655172 | 0.15121  |    0.202128 |
| Pune      |      473 |          41 |    0.17759  | 0.609756 | 0.136574 |    0.297619 |

Demographic parity gap 0.0257; equal opportunity gap 0.1400; selection ratio 0.8564 (not flagged against 0.80).

Selection is lowest in Delhi and highest in Mumbai. With only 25–41 positives per city, a few errors can move recall substantially. Review false positives with local teams and trial a second human check before calls. This limits unnecessary contact but increases workload and may delay useful interventions.

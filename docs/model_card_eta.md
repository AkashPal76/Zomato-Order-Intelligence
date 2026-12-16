# ETA · Lasso

Estimate delivery minutes at checkout, not rider performance.

Trained on 9568 synthetic orders from January–April 2026; evaluated on 2392 stratified holdout orders. The saved pipeline derives restaurant counts from training only. Preparation estimates and dispatch load must be available at checkout. No post-order outcomes are inputs.

RMSE 4.9196 minutes, MAE 3.5356 minutes, R² 0.8887.

| Segment   |   Orders |   RMSE minutes |
|:----------|---------:|---------------:|
| Bengaluru |      518 |        4.62064 |
| Delhi     |      450 |        4.744   |
| Hyderabad |      426 |        4.93114 |
| Mumbai    |      525 |        4.8229  |
| Pune      |      473 |        5.46644 |
| 3–7 km    |     1021 |        4.20033 |
| >7 km     |      330 |        5.58829 |
| Missing   |       91 |       13.7956  |
| ≤3 km     |      950 |        3.59145 |

Distance imputation hides route variation. Show a wider window for long or missing routes, audit errors by city, and never penalise riders for uncertain forecasts. Synthetic performance does not establish live reliability.

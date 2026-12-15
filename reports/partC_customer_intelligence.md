# Part C — Customer intelligence

## K selection

|   K |   within_cluster_sum_squares |   Dunn_index |
|----:|-----------------------------:|-------------:|
|   2 |                     3587.04  |    0.174048  |
|   3 |                      900.643 |    0.334182  |
|   4 |                      811.791 |    0.0108421 |
|   5 |                      741.751 |    0.0137697 |
|   6 |                      702.149 |    0.0281654 |
|   7 |                      667.213 |    0.0281654 |

Chosen K is the highest Dunn score; the WCSS elbow is used as a sanity check.

## Segment profiles

|   segment |   monthly_orders |   avg_order_value_inr |   promo_share |   late_night_share | business_name      | action                  |
|----------:|-----------------:|----------------------:|--------------:|-------------------:|:-------------------|:------------------------|
|         0 |          5.07598 |               647.268 |      0.150118 |          0.401598  | Value loyalists    | Target retention offers |
|         1 |          3.06304 |               280.618 |      0.100843 |          0.0544537 | Occasional premium | Target retention offers |
|         2 |          9.00789 |               421.314 |      0.45079  |          0.0974194 | Promo night owls   | Target retention offers |

PCA explained variance: [0.534105, 0.404573, 0.033699, 0.027622]; components for 95% variance: 3

## Anomaly detection

| method          |   flagged |   true_positive |   precision |   recall |       F1 |
|:----------------|----------:|----------------:|------------:|---------:|---------:|
| z_score         |       120 |             120 |    1        |    1     | 1        |
| IQR             |       156 |             120 |    0.769231 |    1     | 0.869565 |
| IsolationForest |       120 |             117 |    0.975    |    0.975 | 0.975    |

## Isolation Forest sensitivity

| method                |   flagged |   true_positive |   precision |   recall |       F1 |
|:----------------------|----------:|----------------:|------------:|---------:|---------:|
| IsolationForest 0.005 |        60 |              60 |       1     |    0.5   | 0.666667 |
| IsolationForest 0.01  |       120 |             117 |       0.975 |    0.975 | 0.975    |
| IsolationForest 0.02  |       240 |             120 |       0.5   |    1     | 0.666667 |

I would deploy the IQR rule because it is transparent and directly captures the injected high-value baskets. A z-score can fail under skew and masking by many extremes; the positive order-value skew and anomaly table show that robust fences are safer here.

## Recommendation

Matrix sparsity: 0.9178. Global RMSE: 1.175065; item-based RMSE: 0.797552. Item similarity uses positive top-10 neighbours and absolute-similarity normalisation; sparsity makes the global fallback important.

User 1: 71 (2.469076), 58 (2.343936), 56 (2.288605), 46 (2.282392), 6 (2.278685)

User 2: 42 (4.781524), 68 (4.723649), 10 (4.698831), 8 (4.680101), 59 (4.644614)

User 3: 1 (4.000000), 11 (4.000000), 12 (4.000000), 13 (4.000000), 14 (4.000000)
# Part C — Customer intelligence

## 1. Segmentation

|        K |        WCSS |     Dunn |
|---------:|------------:|---------:|
| 2.000000 | 3587.042519 | 0.174048 |
| 3.000000 |  900.642647 | 0.334182 |
| 4.000000 |  811.790502 | 0.010842 |
| 5.000000 |  741.751326 | 0.013770 |
| 6.000000 |  702.148664 | 0.028165 |
| 7.000000 |  667.213076 | 0.028165 |

Choose K=3: WCSS drops by 74.9% from K=2, then only 9.9% from K=3 to 4; Dunn is highest at K=3. Distances are Euclidean on standardised features.

## 2. Profiles and PCA

|   Cluster | Name                    |   Size |   monthly_orders |   avg_order_value_inr |   promo_share |   late_night_share | Action                                      |
|----------:|:------------------------|-------:|-----------------:|----------------------:|--------------:|-------------------:|:--------------------------------------------|
|         0 | Premium late-night      |    338 |         5.075976 |            647.267929 |      0.150118 |           0.401598 | Offer late-night premium restaurant bundles |
|         1 | Occasional budget users |    842 |         3.063040 |            280.618480 |      0.100843 |           0.054454 | Offer low-minimum basket reactivation deals |
|         2 | Frequent promo users    |    620 |         9.007887 |            421.313806 |      0.450790 |           0.097419 | Offer targeted loyalty coupons              |

|       PC |   Variance ratio |   Cumulative |
|---------:|-----------------:|-------------:|
| 1.000000 |         0.534105 |     0.534105 |
| 2.000000 |         0.404573 |     0.938679 |
| 3.000000 |         0.033699 |     0.972378 |
| 4.000000 |         0.027622 |     1.000000 |

Components for 95% variance: 3. Variance sum: 1.000000000.

|   Cluster |       PC1 |       PC2 |
|----------:|----------:|----------:|
|  0.000000 |  1.433960 |  2.230463 |
|  1.000000 | -1.510578 |  0.039807 |
|  2.000000 |  1.269723 | -1.270023 |

PCA is linear and may miss nonlinear behavioural structure. A two-component view discards some variance and does not guarantee preservation of customer distances.

## 3. Anomaly detection

Cleaned orders: 11960; injected truth present: 120 of 120. Median imputation uses combined cleaned data for this unsupervised task only. Truth is used only for scoring.

| Method           |   Flagged |   TP |   Precision |   Recall |       F1 |
|:-----------------|----------:|-----:|------------:|---------:|---------:|
| Z-score          |       120 |  120 |    1.000000 | 1.000000 | 1.000000 |
| IQR              |       156 |  120 |    0.769231 | 1.000000 | 0.869565 |
| Isolation Forest |       120 |  117 |    0.975000 | 0.975000 | 0.975000 |

## 4. Sensitivity

|   Method |   Flagged |   TP |   Precision |   Recall |       F1 |
|---------:|----------:|-----:|------------:|---------:|---------:|
| 0.005000 |        60 |   60 |    1.000000 | 0.500000 | 0.666667 |
| 0.010000 |       120 |  117 |    0.975000 | 0.975000 | 0.975000 |
| 0.020000 |       240 |  120 |    0.500000 | 1.000000 | 0.666667 |

Deploy Z-score as the initial basket-review rule because its F1 (1.0000) is highest among the three primary methods. Part A training order-value skewness is 10.5778, indicating strong right skew. Extreme values can inflate the mean and standard deviation and mask anomalies under a z-score rule; these conditions are present here, although the observed z-score performance shows whether the injected extremes remain detectable. Review flagged baskets rather than automatically rejecting orders; synthetic labels do not establish real-world fraud accuracy.

## 5. Item-based collaborative filtering

Ratings: 19694; users: 2996; restaurants: 80; sparsity: 91.783211%. Training ratings: 15755; test ratings: 3939.

Global mean RMSE: 1.175105; item-based RMSE: 1.005450. Item-based is lower; despite sparse overlaps, positive similarities and user centering capture preference information unavailable to the global mean. Sparse overlap also limits reliable neighbors.

Mean-center observed ratings per user, fill unrated entries with zero for item cosine similarity, use at most ten positive neighbors sorted by similarity then smaller restaurant ID, weight centered ratings by similarity divided by absolute similarity sum. Fall back to user mean, or global training mean for unknown users. No clipping. Evaluation fits only training ratings; recommendations refit all ratings and exclude all known items. Rank by six-decimal prediction then smaller ID.

|     User |     Rank |   Restaurant |   Predicted rating |
|---------:|---------:|-------------:|-------------------:|
| 1.000000 | 1.000000 |    71.000000 |           2.469076 |
| 1.000000 | 2.000000 |    58.000000 |           2.343936 |
| 1.000000 | 3.000000 |    56.000000 |           2.288605 |
| 1.000000 | 4.000000 |    46.000000 |           2.282392 |
| 1.000000 | 5.000000 |     6.000000 |           2.278685 |
| 2.000000 | 1.000000 |    42.000000 |           4.781524 |
| 2.000000 | 2.000000 |    68.000000 |           4.723649 |
| 2.000000 | 3.000000 |    10.000000 |           4.698831 |
| 2.000000 | 4.000000 |     8.000000 |           4.680101 |
| 2.000000 | 5.000000 |    59.000000 |           4.644614 |
| 3.000000 | 1.000000 |     1.000000 |           4.000000 |
| 3.000000 | 2.000000 |    11.000000 |           4.000000 |
| 3.000000 | 3.000000 |    12.000000 |           4.000000 |
| 3.000000 | 4.000000 |    13.000000 |           4.000000 |
| 3.000000 | 5.000000 |    14.000000 |           4.000000 |

All assertions passed, including reference recommendation IDs.

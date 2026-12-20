# Cancellation risk — Stage 2

Positive class: cancelled=1. Train counts: [8942, 626]; test counts: [2235, 157] (negative, positive). Dummy accuracy: 0.934365; no-skill PR-AUC: 0.065635. PR-AUC is reported as average precision. Accuracy is dominated by negatives; ROC-AUC can obscure false positives in rare-event settings. PR-AUC focuses on positive retrieval and precision.

## Leakage audit
Deliberately leaky logistic test ROC-AUC: 0.998022. Refund and actual delivery time are post-order outcomes and excluded thereafter. Order ID and customer ID are identifiers; restaurant ID is replaced by frequency and metadata; order timestamp is replaced by time features; cancelled is target; is_value_outlier is redundant with value. Preparation time and rider load are assumed available estimates/snapshots at order time, as in ETA. Frequency counts use training inputs only, not labels.

## Logistic diagnostics

Logistic

|   precision |    recall |       F1 |   PR_AUC |   ROC_AUC |   TN |   FP |   FN |   TP |    cost |
|------------:|----------:|---------:|---------:|----------:|-----:|-----:|-----:|-----:|--------:|
|    0.684211 | 0.0828025 | 0.147727 | 0.335988 |  0.806116 | 2229 |    6 |  144 |   13 | 7261.71 |

|   order_id |   probability |   prediction |
|-----------:|--------------:|-------------:|
|     100376 |    0.0191177  |            0 |
|     105045 |    0.204628   |            0 |
|     105272 |    0.0112093  |            0 |
|     104708 |    0.00729538 |            0 |
|     101619 |    0.531603   |            1 |

Weighted logistic

|   precision |   recall |       F1 |   PR_AUC |   ROC_AUC |   TN |   FP |   FN |   TP |    cost |
|------------:|---------:|---------:|---------:|----------:|-----:|-----:|-----:|-----:|--------:|
|    0.166428 | 0.738854 | 0.271663 | 0.339106 |   0.80888 | 1654 |  581 |   41 |  116 | 5700.25 |

|   order_id |   probability |   prediction |
|-----------:|--------------:|-------------:|
|     100376 |      0.188557 |            0 |
|     105045 |      0.783899 |            1 |
|     105272 |      0.131911 |            0 |
|     104708 |      0.093748 |            0 |
|     101619 |      0.939055 |            1 |

Manual precision, recall and F1 assertions passed.

## Stratified five-fold CV

| model             |   precision |    recall |        F1 |   PR_AUC |   ROC_AUC |    PR_std |
|:------------------|------------:|----------:|----------:|---------:|----------:|----------:|
| Logistic          |    0.5095   | 0.0510857 | 0.0924312 | 0.262701 |  0.779744 | 0.0344836 |
| XGBoost           |    0.160559 | 0.653333  | 0.257548  | 0.260418 |  0.779016 | 0.0252511 |
| Weighted logistic |    0.153172 | 0.680559  | 0.249974  | 0.249983 |  0.777275 | 0.0298297 |
| SMOTE logistic    |    0.157334 | 0.696559  | 0.256629  | 0.249566 |  0.775325 | 0.0298996 |
| Random forest     |    0.227204 | 0.391441  | 0.286781  | 0.234899 |  0.764255 | 0.0230959 |

Selected Logistic by mean average precision. Near tie (gap below top fold SD): True. SMOTE runs after preprocessing inside training folds only; interpolated dummy features are a limitation.

## Tree pruning

| tree     |   train AP |   test AP |
|:---------|-----------:|----------:|
| Unpruned |   1        | 0.0753267 |
| Pruned   |   0.213571 | 0.210186  |

Root Gini 0.122291610; assertion passed. Train-test gap changed from 0.9247 to 0.0034.

```text
|--- num__distance_km <= 1.52
|   |--- cat__payment_mode_cod <= 0.50
|   |   |--- num__order_value_inr <= 0.02
|   |   |   |--- num__rider_load <= 0.36
|   |   |   |   |--- class: 0
|   |   |   |--- num__rider_load >  0.36
|   |   |   |   |--- class: 0
|   |   |--- num__order_value_inr >  0.02
|   |   |   |--- num__rider_load <= 1.07
|   |   |   |   |--- class: 0
|   |   |   |--- num__rider_load >  1.07
|   |   |   |   |--- class: 0
|   |--- cat__payment_mode_cod >  0.50
|   |   |--- num__rider_load <= 1.78
|   |   |   |--- num__order_value_inr <= 0.05
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  0.05
|   |   |   |   |--- class: 0
|   |   |--- num__rider_load >  1.78
|   |   |   |--- num__order_value_inr <= -0.07
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  -0.07
|   |   |   |   |--- class: 1
|--- num__distance_km >  1.52
|   |--- num__rider_load <= 0.36
|   |   |--- cat__payment_mode_cod <= 0.50
|   |   |   |--- num__order_value_inr <= -0.00
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  -0.00
|   |   |   |   |--- class: 0
|   |   |--- cat__payment_mode_cod >  0.50
|   |   |   |--- num__order_value_inr <= -0.16
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  -0.16
|   |   |   |   |--- class: 0
|   |--- num__rider_load >  0.36
|   |   |--- num__order_value_inr <= -0.27
|   |   |   |--- class: 0
|   |   |--- num__order_value_inr >  -0.27
|   |   |   |--- cat__cuisine_Pizza <= 0.50
|   |   |   |   |--- class: 0
|   |   |   |--- cat__cuisine_Pizza >  0.50
|   |   |   |   |--- class: 0

```

## Cost threshold
OOF sweep 0.05–0.95; minimum cost threshold 0.10; ties choose lowest threshold. Cost is INR per 1,000 orders.

|   threshold |   precision |    recall |       F1 |   PR_AUC |   ROC_AUC |   TN |   FP |   FN |   TP |    cost |
|------------:|------------:|----------:|---------:|---------:|----------:|-----:|-----:|-----:|-----:|--------:|
|         0.1 |    0.21659  | 0.598726  | 0.318105 | 0.335988 |  0.806116 | 1895 |  340 |   63 |   94 | 5292.64 |
|         0.5 |    0.684211 | 0.0828025 | 0.147727 | 0.335988 |  0.806116 | 2229 |    6 |  144 |   13 | 7261.71 |

|   threshold |    cost |
|------------:|--------:|
|        0.05 | 6863.5  |
|        0.06 | 6380.64 |
|        0.07 | 5987.14 |
|        0.08 | 5857.02 |
|        0.09 | 5706.52 |
|        0.1  | 5632.84 |
|        0.11 | 5730.04 |
|        0.12 | 5687.71 |
|        0.13 | 5698.68 |
|        0.14 | 5817.83 |
|        0.15 | 5919.73 |
|        0.16 | 5922.87 |
|        0.17 | 5943.25 |
|        0.18 | 6013.8  |
|        0.19 | 6043.58 |
|        0.2  | 6192.52 |
|        0.21 | 6270.9  |
|        0.22 | 6361.83 |
|        0.23 | 6363.4  |
|        0.24 | 6388.48 |
|        0.25 | 6504.49 |
|        0.26 | 6545.26 |
|        0.27 | 6607.96 |
|        0.28 | 6607.96 |
|        0.29 | 6650.29 |
|        0.3  | 6664.4  |
|        0.31 | 6744.36 |
|        0.32 | 6783.55 |
|        0.33 | 6852.53 |
|        0.34 | 6897.99 |
|        0.35 | 6959.13 |
|        0.36 | 7028.11 |
|        0.37 | 7046.93 |
|        0.38 | 7109.64 |
|        0.39 | 7177.05 |
|        0.4  | 7214.67 |
|        0.41 | 7219.38 |
|        0.42 | 7266.41 |
|        0.43 | 7275.82 |
|        0.44 | 7274.25 |
|        0.45 | 7308.74 |
|        0.46 | 7383.99 |
|        0.47 | 7407.5  |
|        0.48 | 7438.86 |
|        0.49 | 7484.32 |
|        0.5  | 7503.14 |
|        0.51 | 7536.06 |
|        0.52 | 7572.12 |
|        0.53 | 7594.06 |
|        0.54 | 7605.04 |
|        0.55 | 7641.1  |
|        0.56 | 7644.23 |
|        0.57 | 7663.04 |
|        0.58 | 7672.45 |
|        0.59 | 7670.88 |
|        0.6  | 7669.31 |
|        0.61 | 7703.8  |
|        0.62 | 7727.32 |
|        0.63 | 7738.29 |
|        0.64 | 7750.84 |
|        0.65 | 7761.81 |
|        0.66 | 7772.78 |
|        0.67 | 7797.87 |
|        0.68 | 7797.87 |
|        0.69 | 7797.87 |
|        0.7  | 7796.3  |
|        0.71 | 7794.73 |
|        0.72 | 7794.73 |
|        0.73 | 7807.27 |
|        0.74 | 7807.27 |
|        0.75 | 7807.27 |
|        0.76 | 7805.71 |
|        0.77 | 7804.14 |
|        0.78 | 7802.57 |
|        0.79 | 7802.57 |
|        0.8  | 7802.57 |
|        0.81 | 7815.11 |
|        0.82 | 7815.11 |
|        0.83 | 7815.11 |
|        0.84 | 7815.11 |
|        0.85 | 7815.11 |
|        0.86 | 7813.55 |
|        0.87 | 7813.55 |
|        0.88 | 7826.09 |
|        0.89 | 7826.09 |
|        0.9  | 7838.63 |
|        0.91 | 7851.17 |
|        0.92 | 7851.17 |
|        0.93 | 7851.17 |
|        0.94 | 7851.17 |
|        0.95 | 7851.17 |

## XGBoost SHAP (raw log-odds)

| feature               |   mean_abs_SHAP |
|:----------------------|----------------:|
| num__rider_load       |        0.392153 |
| num__distance_km      |        0.379414 |
| cat__payment_mode_cod |        0.367757 |
| num__order_value_inr  |        0.349853 |
| num__promo_used       |        0.18224  |

Highest: order 107570, probability 0.927495, base 0.000445, raw margin 2.548827, reconstructed 2.548827.

| feature                 |   contribution |
|:------------------------|---------------:|
| num__distance_km        |       0.706754 |
| cat__weather_heavy_rain |       0.591811 |
| cat__payment_mode_cod   |       0.468982 |

Operations: num__distance_km raises estimated cancellation risk most among the individual contributions; this is not causal evidence.

Median: order 109495, probability 0.329934, base 0.000445, raw margin -0.708482, reconstructed -0.708482.

| feature              |   contribution |
|:---------------------|---------------:|
| num__distance_km     |       0.907291 |
| num__rider_load      |      -0.506061 |
| num__order_value_inr |      -0.404595 |

Operations: num__distance_km raises estimated cancellation risk most among the individual contributions; this is not causal evidence.

Lowest: order 110665, probability 0.052020, base 0.000445, raw margin -2.902703, reconstructed -2.902703.

| feature          |   contribution |
|:-----------------|---------------:|
| num__rider_load  |      -0.838029 |
| num__distance_km |      -0.555966 |
| num__promo_used  |      -0.555732 |

Operations: num__rider_load lowers estimated cancellation risk most among the individual contributions; this is not causal evidence.

SHAP additivity passed for all three orders. Saved model: 3376 bytes; SHA256 d5bbb85e1f95c3236f6c227f68685578c5edf2026494a982923e69c84551d7c8. Reload prediction assertion passed. Never load untrusted joblib files.
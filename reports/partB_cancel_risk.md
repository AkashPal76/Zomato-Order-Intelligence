# Cancellation risk — Stage 2

Positive class: cancelled=1. Train counts: [8942, 626]; test counts: [2235, 157] (negative, positive). Dummy accuracy: 0.934365; no-skill PR-AUC: 0.065635. PR-AUC is reported as average precision. Accuracy is dominated by negatives; ROC-AUC can obscure false positives in rare-event settings. PR-AUC focuses on positive retrieval and precision.

## Leakage audit
Deliberately leaky logistic test ROC-AUC: 0.998096. Refund and actual delivery time are post-order outcomes and excluded thereafter. Order ID and customer ID are identifiers; restaurant ID is replaced by frequency and metadata; order timestamp is replaced by time features; cancelled is target; is_value_outlier is redundant with value. Preparation time and rider load are assumed available estimates/snapshots at order time, as in ETA. Frequency counts use training inputs only, not labels.

| Excluded raw column | Reason |
|---|---|
| order_id, customer_id | Identifiers |
| restaurant_id | Replaced by frequency and lookup features |
| order_ts | Replaced by time features |
| cancelled | Target |
| refund_issued, delivery_time_min | Post-order outcomes |
| is_value_outlier | Redundant with basket value |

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
| XGBoost           |    0.161454 | 0.659746  | 0.25917   | 0.262863 |  0.781128 | 0.0290478 |
| Logistic          |    0.505207 | 0.0494857 | 0.0896022 | 0.262533 |  0.779721 | 0.0343966 |
| SMOTE logistic    |    0.155631 | 0.69181   | 0.25403   | 0.250323 |  0.775377 | 0.0291057 |
| Weighted logistic |    0.152526 | 0.682159  | 0.24922   | 0.249559 |  0.777249 | 0.0293241 |
| Random forest     |    0.236411 | 0.399454  | 0.296531  | 0.236279 |  0.76569  | 0.0298693 |

Selected XGBoost by mean average precision. Near tie (gap below top fold SD): True. SMOTE runs after preprocessing inside training folds only; interpolated dummy features are a limitation.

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
OOF sweep 0.05–0.95; minimum cost threshold 0.59; ties choose lowest threshold. Cost is INR per 1,000 orders.

|   threshold |   precision |   recall |       F1 |   PR_AUC |   ROC_AUC |   TN |   FP |   FN |   TP |    cost |
|------------:|------------:|---------:|---------:|---------:|----------:|-----:|-----:|-----:|-----:|--------:|
|        0.59 |    0.230024 | 0.605096 | 0.333333 |  0.34107 |  0.804732 | 1917 |  318 |   62 |   95 | 5104.52 |
|        0.5  |    0.178233 | 0.719745 | 0.285714 |  0.34107 |  0.804732 | 1714 |  521 |   44 |  113 | 5474.5  |

|   threshold |     cost |
|------------:|---------:|
|        0.05 | 13999.8  |
|        0.06 | 13977.8  |
|        0.07 | 13916.7  |
|        0.08 | 13855.6  |
|        0.09 | 13733.3  |
|        0.1  | 13617.3  |
|        0.11 | 13477.7  |
|        0.12 | 13330.4  |
|        0.13 | 13096.8  |
|        0.14 | 12839.7  |
|        0.15 | 12635.9  |
|        0.16 | 12388.2  |
|        0.17 | 12112.2  |
|        0.18 | 11809.7  |
|        0.19 | 11497.7  |
|        0.2  | 11212.4  |
|        0.21 | 10883.2  |
|        0.22 | 10651.1  |
|        0.23 | 10442.6  |
|        0.24 | 10146.3  |
|        0.25 |  9818.67 |
|        0.26 |  9520.8  |
|        0.27 |  9248.01 |
|        0.28 |  9009.72 |
|        0.29 |  8763.59 |
|        0.3  |  8517.45 |
|        0.31 |  8238.4  |
|        0.32 |  8109.85 |
|        0.33 |  7970.32 |
|        0.34 |  7819.82 |
|        0.35 |  7684.99 |
|        0.36 |  7545.46 |
|        0.37 |  7360.47 |
|        0.38 |  7164.51 |
|        0.39 |  7061.04 |
|        0.4  |  6890.15 |
|        0.41 |  6760.03 |
|        0.42 |  6697.32 |
|        0.43 |  6593.85 |
|        0.44 |  6523.31 |
|        0.45 |  6404.16 |
|        0.46 |  6338.32 |
|        0.47 |  6266.2  |
|        0.48 |  6195.65 |
|        0.49 |  6115.7  |
|        0.5  |  6038.88 |
|        0.51 |  5971.47 |
|        0.52 |  5940.11 |
|        0.53 |  5855.46 |
|        0.54 |  5792.75 |
|        0.55 |  5722.2  |
|        0.56 |  5684.57 |
|        0.57 |  5656.35 |
|        0.58 |  5637.54 |
|        0.59 |  5614.03 |
|        0.6  |  5617.16 |
|        0.61 |  5664.19 |
|        0.62 |  5667.33 |
|        0.63 |  5772.37 |
|        0.64 |  5777.07 |
|        0.65 |  5788.04 |
|        0.66 |  5833.51 |
|        0.67 |  5902.49 |
|        0.68 |  6007.53 |
|        0.69 |  6090.61 |
|        0.7  |  6106.29 |
|        0.71 |  6170.57 |
|        0.72 |  6175.27 |
|        0.73 |  6248.95 |
|        0.74 |  6305.39 |
|        0.75 |  6369.67 |
|        0.76 |  6498.22 |
|        0.77 |  6669.11 |
|        0.78 |  6818.04 |
|        0.79 |  6871.34 |
|        0.8  |  6935.62 |
|        0.81 |  7037.52 |
|        0.82 |  7098.66 |
|        0.83 |  7178.62 |
|        0.84 |  7274.25 |
|        0.85 |  7354.2  |
|        0.86 |  7454.54 |
|        0.87 |  7562.71 |
|        0.88 |  7652.07 |
|        0.89 |  7695.97 |
|        0.9  |  7769.65 |
|        0.91 |  7805.71 |
|        0.92 |  7827.65 |
|        0.93 |  7840.2  |
|        0.94 |  7838.63 |
|        0.95 |  7851.17 |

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

SHAP additivity passed for all three orders. Saved model: 25212 bytes; SHA256 2c9664b65803ba02ae7e6e9a73f7118d285e9413a830af11ff477c0956b165d0. Reload prediction assertion passed. Never load untrusted joblib files.
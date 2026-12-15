# Part A verification

Executed in the build environment:

```text
python data/generate_data.py
orders.csv rows: 12400 | unique order_id: 12000 | duplicates: 400
cancel rate (clean): 0.0653 | restaurants 240 | customers 1800
interactions: 19694 sparsity: 0.9179 | tickets 600 | docs 18 | golden 16
PYTHONPATH=. python scripts/partA_clean_and_audit.py
Cleaned rows: 11960; train: 9568; test: 2392; missing after imputation: 0; max NumPy difference: 1.06581410364e-13
All Part A assertions passed.
```

Fresh-clone and Windows execution not yet verified.

## Part B Stage 1 (build environment, Python 3.13)
```text
Linear design rank: 32 32
KNN search complete
Ridge search complete
Lasso search complete
ElasticNet search complete
/opt/pyvenv/lib/python3.13/site-packages/sklearn/ensemble/_forest.py:611: UserWarning: Some inputs do not have OOB scores. This probably means too few trees were used to compute any reliable OOB estimates.
  warn(
/opt/pyvenv/lib/python3.13/site-packages/sklearn/ensemble/_forest.py:611: UserWarning: Some inputs do not have OOB scores. This probably means too few trees were used to compute any reliable OOB estimates.
  warn(
/opt/pyvenv/lib/python3.13/site-packages/sklearn/ensemble/_forest.py:611: UserWarning: Some inputs do not have OOB scores. This probably means too few trees were used to compute any reliable OOB estimates.
  warn(
/opt/pyvenv/lib/python3.13/site-packages/sklearn/ensemble/_forest.py:611: UserWarning: Some inputs do not have OOB scores. This probably means too few trees were used to compute any reliable OOB estimates.
  warn(
/opt/pyvenv/lib/python3.13/site-packages/sklearn/ensemble/_forest.py:611: UserWarning: Some inputs do not have OOB scores. This probably means too few trees were used to compute any reliable OOB estimates.
  warn(
/opt/pyvenv/lib/python3.13/site-packages/sklearn/ensemble/_forest.py:611: UserWarning: Some inputs do not have OOB scores. This probably means too few trees were used to compute any reliable OOB estimates.
  warn(
XGBoost search complete
FINAL Lasso: baseline RMSE=14.749624; test RMSE=4.919567; reduction=66.65%; runs=62; bytes=3489

```
Forest OOB warning: 15 trees leave some rows without OOB predictions; treat the OOB score as approximate. Windows and fresh-clone execution remain unverified.

## Part B Stage 2 verification
Executed in Linux / Python 3.13; Windows and fresh clone not verified.
```text
Logistic {'precision': 0.505207336523126, 'recall': 0.049485714285714286, 'F1': 0.08960223632478906, 'PR_AUC': 0.26253327923321707, 'ROC_AUC': 0.7797214331734504, 'model': 'Logistic', 'PR_std': np.float64(0.0343966280316305)}
Weighted logistic {'precision': 0.15252632568705654, 'recall': 0.6821587301587302, 'F1': 0.2492200711049001, 'PR_AUC': 0.24955859125826615, 'ROC_AUC': 0.7772494927623007, 'model': 'Weighted logistic', 'PR_std': np.float64(0.029324121042148904)}
SMOTE logistic {'precision': 0.1556312200836425, 'recall': 0.6918095238095239, 'F1': 0.2540300298526438, 'PR_AUC': 0.25032311947286334, 'ROC_AUC': 0.7753769946182445, 'model': 'SMOTE logistic', 'PR_std': np.float64(0.02910566416227201)}
Random forest {'precision': 0.23641055658586457, 'recall': 0.39945396825396823, 'F1': 0.29653067862027366, 'PR_AUC': 0.23627943400080942, 'ROC_AUC': 0.76569038740728, 'model': 'Random forest', 'PR_std': np.float64(0.02986926849291527)}
XGBoost {'precision': 0.16145413048702084, 'recall': 0.6597460317460317, 'F1': 0.2591699564009558, 'PR_AUC': 0.26286266186472346, 'ROC_AUC': 0.7811284934611689, 'model': 'XGBoost', 'PR_std': np.float64(0.02904782190547254)}
Manual metrics, Gini, SHAP and reload assertions passed.
 threshold  precision   recall       F1  PR_AUC  ROC_AUC   TN  FP  FN  TP        cost
      0.59   0.230024 0.605096 0.333333 0.34107 0.804732 1917 318  62  95 5104.515050
      0.50   0.178233 0.719745 0.285714 0.34107 0.804732 1714 521  44 113 5474.498328
FINAL XGBoost 0.59 25212

```

## Stage 3 verification (CPU build environment)
Command: `python -m scripts.partB_neural`

```text
Parameter counts: 4673 4673
Best epoch 6; stopped 14; reload delta 0.0; bytes 25269
  model  threshold   PR_AUC   recall  precision  cost_INR_per_1000  FP  FN
XGBoost       0.59 0.341070 0.605096   0.230024        5104.515050 318  62
    MLP       0.69 0.252209 0.394904   0.233083        6045.150502 204  95
Recommendation: XGBoost
```
Windows and fresh-clone reproduction pending. PyTorch 2.10.0+cpu used.

## Part C verification (build environment)

Command: `python -m scripts.partC_customer_intelligence`

```text
|        K |        WCSS |     Dunn |
|---------:|------------:|---------:|
| 2.000000 | 3587.042519 | 0.174048 |
| 3.000000 |  900.642647 | 0.334182 |
| 4.000000 |  811.790502 | 0.010842 |
| 5.000000 |  741.751326 | 0.013770 |
| 6.000000 |  702.148664 | 0.028165 |
| 7.000000 |  667.213076 | 0.028165 |
|   Cluster | Name                    |   Size |   monthly_orders |   avg_order_value_inr |   promo_share |   late_night_share | Action                                      |
|----------:|:------------------------|-------:|-----------------:|----------------------:|--------------:|-------------------:|:--------------------------------------------|
|         0 | Premium late-night      |    338 |         5.075976 |            647.267929 |      0.150118 |           0.401598 | Offer late-night premium restaurant bundles |
|         1 | Occasional budget users |    842 |         3.063040 |            280.618480 |      0.100843 |           0.054454 | Offer low-minimum basket reactivation deals |
|         2 | Frequent promo users    |    620 |         9.007887 |            421.313806 |      0.450790 |           0.097419 | Offer targeted loyalty coupons              |
PCA [0.53410529 0.4045735  0.03369914 0.02762207] 3
| Method           |   Flagged |   TP |   Precision |   Recall |       F1 |
|:-----------------|----------:|-----:|------------:|---------:|---------:|
| Z-score          |       120 |  120 |    1.000000 | 1.000000 | 1.000000 |
| IQR              |       156 |  120 |    0.769231 | 1.000000 | 0.869565 |
| Isolation Forest |       120 |  117 |    0.975000 | 0.975000 | 0.975000 |
|   Method |   Flagged |   TP |   Precision |   Recall |       F1 |
|---------:|----------:|-----:|------------:|---------:|---------:|
| 0.005000 |        60 |   60 |    1.000000 | 0.500000 | 0.666667 |
| 0.010000 |       120 |  117 |    0.975000 | 0.975000 | 0.975000 |
| 0.020000 |       240 |  120 |    0.500000 | 1.000000 | 0.666667 |
Sparsity 0.9178321094793057 RMSE 1.1751047618172348 1.005450194171044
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
Part C assertions passed.

```

Windows and fresh-clone verification pending.

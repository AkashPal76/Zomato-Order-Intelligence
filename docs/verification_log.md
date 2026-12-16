# Windows clean-clone verification

16 December 2026 · Local Git clone of main at 6d24181 · CPython 3.12.16 · CPU only.
The isolated uv environment resolved 114 packages from the pinned requirements and CPU wheel index. The cached XGBoost 3.1.3 Windows wheel matched the published SHA-256. Thread limits: OPENBLAS_NUM_THREADS=1 and OMP_NUM_THREADS=2. Commands below use the environment interpreter with UTF-8 enabled.

```text
uv pip check --python .venvcheck/Scripts/python.exe
Checked 114 packages in 6ms
All installed packages are compatible
```

## Reproduction results

Selected stdout in execution order; all commands exited 0. Full fold and segment tables are in the reports. The regenerated training file and experiment log matched the original. Only the two serialized pipelines and their report hashes/sizes changed before the service checks. Those rebuilt artifacts are now committed.

~~~text
python data/generate_data.py
orders.csv rows: 12400 | unique order_id: 12000 | duplicates: 400
cancel rate (clean): 0.0653 | restaurants 240 | customers 1800
interactions: 19694 sparsity: 0.9179 | tickets 600 | docs 18 | golden 16

python -m scripts.partA_clean_and_audit
Cleaned rows: 11960; train: 9568; test: 2392; missing after imputation: 0; max NumPy difference: 1.06581410364e-13
All Part A assertions passed.

python -m scripts.partB_eta
Linear design rank: 32 32
KNN search complete
Ridge search complete
Lasso search complete
ElasticNet search complete
XGBoost search complete
FINAL Lasso: baseline RMSE=14.749624; test RMSE=4.919567; reduction=66.65%; runs=62; bytes=3492

python -m scripts.partB_cancel
Manual metrics, Gini, SHAP and reload assertions passed.
 threshold  precision   recall       F1  PR_AUC  ROC_AUC   TN  FP  FN  TP        cost
      0.59   0.230024 0.605096 0.333333 0.34107 0.804732 1917 318  62  95 5104.515050
      0.50   0.178233 0.719745 0.285714 0.34107 0.804732 1714 521  44 113 5474.498328
FINAL XGBoost 0.59 25212

python -m scripts.partB_neural
Parameter counts: 4673 4673
Best epoch 6; stopped 14; reload delta 0.0; bytes 25269
  model  threshold   PR_AUC   recall  precision  cost_INR_per_1000  FP  FN
XGBoost       0.59 0.341070 0.605096   0.230024        5104.515050 318  62
    MLP       0.69 0.252145 0.394904   0.231343        6057.692308 206  95
Recommendation: XGBoost

python -m scripts.partC_customer_intelligence
Part C assertions passed.

python -m scripts.partD_build_index
Collection count: 18 dimension: 201
Filtered refund: [('ZPOL-RF-03', 0.36978280544281006), ('ZPOL-RF-02', 0.19632172584533691), ('ZPOL-RF-01', 0.0)]

python -m scripts.partD_evaluate
Hit@3 [0.75 0.75 0.75 0.75] MRR [0.62239583 0.62239583 0.62239583 0.62239583] threshold 0.3 combined 0.5833333333333334 judge [2.8125 4.125  2.8125 5.     5.    ]
Part D offline evaluation completed; Chroma verified: True

python -m scripts.partE_review
RMSE 4.9196 minutes, MAE 3.5356 minutes, R² 0.8887. At threshold 0.59: average precision 0.34107, precision 0.2300, recall 0.6051, cost INR 5104.52 per 1,000 orders. Demographic parity gap 0.0257; equal opportunity gap 0.1400; selection ratio 0.8564 (not flagged against 0.80).
Distance PSI 0.0030851763832063805 4.894525197166615
         Score               Action  Orders  Orders/1000    INR/1000
        < 0.59            No action    1979   827.341137 3110.367893
0.59 to < 0.78 Confirmation message     312   130.434783 1630.434783
       >= 0.78   Human support call     101    42.224080  363.712375
cancel_mlp.pt 25269 6fa8d5030c0994ab3d3163211686405b8d727e64458c89c64dc0c8cc2b952fbb
cancel_pipeline.joblib 25212 9f6d0289c058ed81572a435517b88ffe0293609ef8ad94e32fec4ddaabdf5686
eta_pipeline.joblib 3492 8a1e632b185c98d59376f49d635e5388ddbb1718f470f7007dd23bdff722f956
~~~

## Additional checks

With SUPPORT_NEURAL=1 and HF_HUB_OFFLINE=1, the existing local semantic index passed the API tests using cached weights. This was a separate check, not part of the clean clone.

~~~text
python -m tests.api_checks
5 held-out orders: max ETA and risk differences 7.105427357601002e-15 0.0
Six endpoints 200; invalid items, weather and timestamp 422; injection refused; support available: True

python -m tests.gate_checks
Rejected baseline ETA, constant risk, NaN, invalid risk, zero ETA and invalid flag.
~~~

<details>
<summary>Earlier build logs (superseded by the Windows run above)</summary>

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
Forest OOB warning: 15 trees leave some rows without OOB predictions; treat the OOB score as approximate.

## Part B Stage 2 verification
Executed in Linux / Python 3.13.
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
PyTorch 2.10.0+cpu used.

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

</details>

## Part E verification

Command: `python -m scripts.partE_verify`

~~~text
python -m tests.api_checks
5 held-out orders: max ETA and risk differences 7.105427357601002e-15 0.0
Six endpoints 200; invalid items, weather and timestamp 422; injection refused; support available: True
exit 0
~~~

~~~text
python -m mlops.pipeline_gates
ETA RMSE 4.919567, baseline 14.749624
AP 0.341070, minimum 0.131271
DATA PASS
MODEL PASS
OUTPUT PASS
exit 0
~~~

~~~text
python -m mlops.pipeline_gates --fail-demo
ETA RMSE 4.919567, baseline 14.749624
AP 0.341070, minimum 0.131271
DATA FAIL eta constant feature: items, eta constant transformed feature, cancel constant feature: items, cancel constant transformed feature
MODEL PASS
OUTPUT PASS
exit 1
~~~

Docker CLI unavailable; image build and run not executed. Local Uvicorn fallback:

~~~text
python -m uvicorn app.main:app --host 127.0.0.1 --port 64472
GET /health 200 {"status":"ok"}
~~~

200 sequential TestClient requests (100 per prediction route), middleware latency in milliseconds. P99 exposes waits experienced by the slowest customers that an average conceals.

| P50 | P95 | P99 |
| ---: | ---: | ---: |
| 55.314 | 64.789 | 71.224 |

Errors: 0; last 100 cancellation flags: 21.0%.

First 20 records:

~~~jsonl
{"timestamp": "2026-12-16T16:09:03.534497+00:00", "endpoint": "/predict/eta", "model_version": "8a1e632b185c", "prediction": 89.58987539325528, "confidence": null, "latency_ms": 72.9282, "status": 200}
{"timestamp": "2026-12-16T16:09:03.601589+00:00", "endpoint": "/predict/cancel-risk", "model_version": "48309a76b1d5", "prediction": {"flag": 0, "score": 0.2539882957935333}, "confidence": 0.7460117042064667, "latency_ms": 61.3384, "status": 200}
{"timestamp": "2026-12-16T16:09:03.662926+00:00", "endpoint": "/predict/eta", "model_version": "8a1e632b185c", "prediction": 63.78377525591992, "confidence": null, "latency_ms": 56.3011, "status": 200}
{"timestamp": "2026-12-16T16:09:03.727585+00:00", "endpoint": "/predict/cancel-risk", "model_version": "48309a76b1d5", "prediction": {"flag": 0, "score": 0.32562294602394104}, "confidence": 0.674377053976059, "latency_ms": 55.7023, "status": 200}
{"timestamp": "2026-12-16T16:09:03.783325+00:00", "endpoint": "/predict/eta", "model_version": "8a1e632b185c", "prediction": 39.683895056440214, "confidence": null, "latency_ms": 50.3478, "status": 200}
{"timestamp": "2026-12-16T16:09:03.840053+00:00", "endpoint": "/predict/cancel-risk", "model_version": "48309a76b1d5", "prediction": {"flag": 0, "score": 0.342669278383255}, "confidence": 0.657330721616745, "latency_ms": 52.7859, "status": 200}
{"timestamp": "2026-12-16T16:09:03.894280+00:00", "endpoint": "/predict/eta", "model_version": "8a1e632b185c", "prediction": 68.31351451819545, "confidence": null, "latency_ms": 47.9572, "status": 200}
{"timestamp": "2026-12-16T16:09:03.954214+00:00", "endpoint": "/predict/cancel-risk", "model_version": "48309a76b1d5", "prediction": {"flag": 0, "score": 0.577309250831604}, "confidence": 0.422690749168396, "latency_ms": 53.7745, "status": 200}
{"timestamp": "2026-12-16T16:09:04.009585+00:00", "endpoint": "/predict/eta", "model_version": "8a1e632b185c", "prediction": 65.49583748050134, "confidence": null, "latency_ms": 50.449, "status": 200}
{"timestamp": "2026-12-16T16:09:04.065721+00:00", "endpoint": "/predict/cancel-risk", "model_version": "48309a76b1d5", "prediction": {"flag": 0, "score": 0.5603480935096741}, "confidence": 0.4396519064903259, "latency_ms": 52.5671, "status": 200}
{"timestamp": "2026-12-16T16:09:04.120664+00:00", "endpoint": "/predict/eta", "model_version": "8a1e632b185c", "prediction": 51.147812176943006, "confidence": null, "latency_ms": 48.6929, "status": 200}
{"timestamp": "2026-12-16T16:09:04.179088+00:00", "endpoint": "/predict/cancel-risk", "model_version": "48309a76b1d5", "prediction": {"flag": 0, "score": 0.17585304379463196}, "confidence": 0.824146956205368, "latency_ms": 51.6963, "status": 200}
{"timestamp": "2026-12-16T16:09:04.234871+00:00", "endpoint": "/predict/eta", "model_version": "8a1e632b185c", "prediction": 42.45579939531409, "confidence": null, "latency_ms": 50.0232, "status": 200}
{"timestamp": "2026-12-16T16:09:04.296194+00:00", "endpoint": "/predict/cancel-risk", "model_version": "48309a76b1d5", "prediction": {"flag": 1, "score": 0.6103050112724304}, "confidence": 0.6103050112724304, "latency_ms": 55.6399, "status": 200}
{"timestamp": "2026-12-16T16:09:04.354240+00:00", "endpoint": "/predict/eta", "model_version": "8a1e632b185c", "prediction": 63.6259952807866, "confidence": null, "latency_ms": 52.9687, "status": 200}
{"timestamp": "2026-12-16T16:09:04.412059+00:00", "endpoint": "/predict/cancel-risk", "model_version": "48309a76b1d5", "prediction": {"flag": 0, "score": 0.2054004818201065}, "confidence": 0.7945995181798935, "latency_ms": 53.6376, "status": 200}
{"timestamp": "2026-12-16T16:09:04.468864+00:00", "endpoint": "/predict/eta", "model_version": "8a1e632b185c", "prediction": 52.139306919016526, "confidence": null, "latency_ms": 51.5124, "status": 200}
{"timestamp": "2026-12-16T16:09:04.530842+00:00", "endpoint": "/predict/cancel-risk", "model_version": "48309a76b1d5", "prediction": {"flag": 0, "score": 0.48940309882164}, "confidence": 0.51059690117836, "latency_ms": 58.332, "status": 200}
{"timestamp": "2026-12-16T16:09:04.591067+00:00", "endpoint": "/predict/eta", "model_version": "8a1e632b185c", "prediction": 46.239442502446714, "confidence": null, "latency_ms": 51.9999, "status": 200}
{"timestamp": "2026-12-16T16:09:04.649527+00:00", "endpoint": "/predict/cancel-risk", "model_version": "48309a76b1d5", "prediction": {"flag": 0, "score": 0.2866657078266144}, "confidence": 0.7133342921733856, "latency_ms": 53.2687, "status": 200}
~~~

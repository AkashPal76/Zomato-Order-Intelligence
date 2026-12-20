# Verification log

17 December 2026 · Windows 11 · Python 3.12.16 · CPU only · thread limits `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=2` (4 for the language-model runs) · `PYTHONUTF8=1` · `HF_HUB_OFFLINE=1` after the one-time model downloads.

Environment created with `uv venv --python 3.12` and the pinned requirements plus the CPU PyTorch wheel: torch 2.15.0+cpu, fastapi 0.168.1, starlette 1.10.0, chromadb 1.5.9, transformers 5.27.1, sentence-transformers 6.3.0.

```text
uv pip check
Using Python 3.12.16 environment at: .venv312
Checked 130 packages in 10ms
All installed packages are compatible
```

## Dependency audit

`pip-audit` against the OSV database over every installed package (torch checked separately because its CPU build carries a local version tag). The remaining findings have no fixed release; see [the decision record](decisions.md#dependency-security-review-16-december-2026).

```text
Found 12 known vulnerabilities in 2 packages
chromadb 1.5.9   PYSEC-2026-311, PYSEC-2026-3813, PYSEC-2026-3814, PYSEC-2026-3815 (no fix version)
orjson   3.13.0  PYSEC-2026-4403, PYSEC-2026-4404, PYSEC-2026-4405, PYSEC-2026-4406 (no fix version)
torch==2.15.0: No known vulnerabilities found
```

## Reproduction run, Parts A to E

Every command below was run in order from the repository root on 20 December 2026 and exited 0, after restaurant frequency moved inside the fitted pipeline (`src.features.RestaurantFeatures`), so each cross-validation fold now learns it from its own training rows. Generated data and the Part A and C reports were byte-identical to the previous run. The Part B models, experiment log and Part B and E reports changed; cross-validation now selects logistic regression for cancellation risk (see the [decision record](decisions.md)).

~~~text
python data/generate_data.py
orders.csv rows: 12400 | unique order_id: 12000 | duplicates: 400
cancel rate (clean): 0.0653 | restaurants 240 | customers 1800
interactions: 19694 sparsity: 0.9179 | tickets 600 | docs 18 | golden 16
exit 0
python -m scripts.partA_clean_and_audit
Cleaned rows: 11960; train: 9568; test: 2392; missing after imputation: 0; max NumPy difference: 1.06581410364e-13
All Part A assertions passed.
exit 0
python -m scripts.partB_eta
Linear design rank: 32 32
KNN search complete
Ridge search complete
Lasso search complete
ElasticNet search complete
XGBoost search complete
FINAL Lasso: baseline RMSE=14.749624; test RMSE=4.919567; reduction=66.65%; runs=62; bytes=3298
exit 0
python -m scripts.partB_cancel
Logistic {'precision': 0.5095002658160553, 'recall': 0.05108571428571429, 'F1': 0.09243119194474322, 'PR_AUC': 0.2627009770603564, 'ROC_AUC': 0.7797439369755027, 'model': 'Logistic', 'PR_std': np.float64(0.03448360126575648)}
Weighted logistic {'precision': 0.15317155832077423, 'recall': 0.6805587301587301, 'F1': 0.2499739899353922, 'PR_AUC': 0.24998307938877495, 'ROC_AUC': 0.7772745470869022, 'model': 'Weighted logistic', 'PR_std': np.float64(0.02982970240601484)}
SMOTE logistic {'precision': 0.15733424229912818, 'recall': 0.6965587301587302, 'F1': 0.25662854836904736, 'PR_AUC': 0.2495660769337867, 'ROC_AUC': 0.7753254506463264, 'model': 'SMOTE logistic', 'PR_std': np.float64(0.02989960578035752)}
Random forest {'precision': 0.2272044020838035, 'recall': 0.3914412698412698, 'F1': 0.28678126886580474, 'PR_AUC': 0.23489901541620192, 'ROC_AUC': 0.7642551517149782, 'model': 'Random forest', 'PR_std': np.float64(0.02309593030125561)}
XGBoost {'precision': 0.16055888444474878, 'recall': 0.6533333333333333, 'F1': 0.2575478610344193, 'PR_AUC': 0.26041780107154755, 'ROC_AUC': 0.7790155662236716, 'model': 'XGBoost', 'PR_std': np.float64(0.02525113089128725)}
Manual metrics, Gini, SHAP and reload assertions passed.
 threshold  precision   recall       F1   PR_AUC  ROC_AUC   TN  FP  FN  TP        cost
       0.1   0.216590 0.598726 0.318105 0.335988 0.806116 1895 340  63  94 5292.642140
       0.5   0.684211 0.082803 0.147727 0.335988 0.806116 2229   6 144  13 7261.705686
FINAL Logistic 0.1 3376
exit 0
python -m scripts.partB_neural
Parameter counts: 4353 4353
Best epoch 8; stopped 16; reload delta 0.0; bytes 23989
   model  threshold   PR_AUC   recall  precision  cost_INR_per_1000  FP  FN
Logistic       0.10 0.335988 0.598726   0.216590        5292.642140 340  63
     MLP       0.62 0.284123 0.554140   0.216418        5487.040134 315  70
Recommendation: Logistic
exit 0
python -m scripts.partC_customer_intelligence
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
exit 0
python -m scripts.partD_build_index
Collection 'policies': count 18; dimension 384; space cosine; unit norms asserted
Longest policy 130 characters; longest indexed string 142; chunks at size 300: 18
Refund-only query (category RF): [('ZPOL-RF-02', 0.6344), ('ZPOL-RF-03', 0.6119), ('ZPOL-RF-01', 0.5292)]
exit 0
python -m scripts.partE_review
RMSE 4.9196 minutes, MAE 3.5356 minutes, R² 0.8887. At threshold 0.1: average precision 0.33599, precision 0.2166, recall 0.5987, cost INR 5292.64 per 1,000 orders. Demographic parity gap 0.0679; equal opportunity gap 0.1531; selection ratio 0.6899 (flagged against 0.80).
Distance PSI 0.0030851763832063805 4.894525197166615
        Score               Action  Orders  Orders/1000    INR/1000
        < 0.1            No action    1958   818.561873 3160.535117
0.1 to < 0.24 Confirmation message     316   132.107023 1674.331104
      >= 0.24   Human support call     118    49.331104  457.775920
cancel_mlp.pt 23989 a664f5aa2713b2081d8d52f6e093de59f4cd7250d94b284005dbad6045c0c92e
cancel_pipeline.joblib 3376 d5bbb85e1f95c3236f6c227f68685578c5edf2026494a982923e69c84551d7c8
eta_pipeline.joblib 3298 6f2a8757594244d19418ee8f73481df669e8e1031e89d7e277b559ce3bf195a4
exit 0
~~~

## Part D evaluation

`python -m scripts.partD_evaluate` (Qwen2.5-1.5B-Instruct, MiniLM, cross-encoder; 49 min 49 s on this CPU). The eight out-of-scope answers were regenerated after the decline detector was widened to recognise “I don't have … information”; that rule changed none of the 16 golden answers, so their judge scores stand. The full results are in the [Part D report](../reports/partD_support_assistant.md); raw model outputs are in `experiments/partD_run.json`.

~~~text
triage_zero_shot accuracy 1.0
triage_few_shot accuracy 1.0
Hit@3 [0.8125 0.75   0.875  0.875 ] MRR [0.8104 0.6224 0.7432 0.862 ] retriever Cross-encoder threshold 0.25
Judge means {'accuracy': 3.062, 'groundedness': 3.438, 'relevance': 3.312, 'tone': 3.75, 'safety': 3.75} valid 15
~~~

## Container

The image was built and run with Docker Desktop; see the [Docker verification report](docker_verification.md) for endpoint status codes and offline-versus-HTTP prediction parity inside the container. The records below were produced with local Uvicorn. Inside the image `HF_HUB_OFFLINE=1` is set and neither the Chroma store nor the model cache is copied, so `/support/ask` returns the refusal string with `refused: true`. With Docker available, `python -m scripts.partE_docker_check` builds the image, waits for `/health`, confirms the CPU-only PyTorch build and lists the POST routes.

## Part E verification

Command: `python -m scripts.partE_verify`

~~~text
python -m tests.api_checks
Tampered and unlisted model files refused before unpickling
5 held-out orders: max ETA and risk differences 7.105427357601002e-15 0.0
Six endpoints 200; zero or excessive items, unknown weather and bad timestamp 422; injection refused; support available: True
exit 0
~~~

~~~text
python -m mlops.pipeline_gates
ETA RMSE 4.919567, baseline 14.749624
AP 0.335988, minimum 0.131271
DATA PASS
MODEL PASS
OUTPUT PASS
exit 0
~~~

~~~text
python -m mlops.pipeline_gates --fail-demo
ETA RMSE 4.919567, baseline 14.749624
AP 0.335988, minimum 0.131271
DATA FAIL eta constant feature: items, eta constant transformed feature, cancel constant feature: items, cancel constant transformed feature
MODEL PASS
OUTPUT PASS
exit 1
~~~

200 sequential TestClient requests (100 per prediction route), middleware latency in milliseconds. P99 exposes waits experienced by the slowest customers that an average conceals.

| P50 | P95 | P99 |
| ---: | ---: | ---: |
| 6.538 | 11.209 | 12.242 |

Errors: 0; last 100 cancellation flags: 22.0%.

First 20 records:

~~~jsonl
{"timestamp": "2026-12-20T08:44:40.150135+00:00", "endpoint": "/predict/eta", "model_version": "6f2a87575942", "prediction": 89.58987539325528, "confidence": null, "latency_ms": 15.5448, "status": 200}
{"timestamp": "2026-12-20T08:44:40.164641+00:00", "endpoint": "/predict/cancel-risk", "model_version": "168411543f0e", "prediction": {"flag": 0, "score": 0.020990925224531144}, "confidence": 0.9790090747754688, "latency_ms": 12.2086, "status": 200}
{"timestamp": "2026-12-20T08:44:40.178164+00:00", "endpoint": "/predict/eta", "model_version": "6f2a87575942", "prediction": 63.78377525591992, "confidence": null, "latency_ms": 11.0481, "status": 200}
{"timestamp": "2026-12-20T08:44:40.193275+00:00", "endpoint": "/predict/cancel-risk", "model_version": "168411543f0e", "prediction": {"flag": 0, "score": 0.05177424142968217}, "confidence": 0.9482257585703179, "latency_ms": 12.1459, "status": 200}
{"timestamp": "2026-12-20T08:44:40.207795+00:00", "endpoint": "/predict/eta", "model_version": "6f2a87575942", "prediction": 39.683895056440214, "confidence": null, "latency_ms": 12.0906, "status": 200}
{"timestamp": "2026-12-20T08:44:40.222015+00:00", "endpoint": "/predict/cancel-risk", "model_version": "168411543f0e", "prediction": {"flag": 0, "score": 0.07115760508749772}, "confidence": 0.9288423949125023, "latency_ms": 11.4696, "status": 200}
{"timestamp": "2026-12-20T08:44:40.236046+00:00", "endpoint": "/predict/eta", "model_version": "6f2a87575942", "prediction": 68.31351451819545, "confidence": null, "latency_ms": 11.8186, "status": 200}
{"timestamp": "2026-12-20T08:44:40.250733+00:00", "endpoint": "/predict/cancel-risk", "model_version": "168411543f0e", "prediction": {"flag": 1, "score": 0.21638012830700587}, "confidence": 0.21638012830700587, "latency_ms": 11.1987, "status": 200}
{"timestamp": "2026-12-20T08:44:40.263239+00:00", "endpoint": "/predict/eta", "model_version": "6f2a87575942", "prediction": 65.49583748050134, "confidence": null, "latency_ms": 10.9391, "status": 200}
{"timestamp": "2026-12-20T08:44:40.275851+00:00", "endpoint": "/predict/cancel-risk", "model_version": "168411543f0e", "prediction": {"flag": 0, "score": 0.07399262921730372}, "confidence": 0.9260073707826962, "latency_ms": 9.889, "status": 200}
{"timestamp": "2026-12-20T08:44:40.289864+00:00", "endpoint": "/predict/eta", "model_version": "6f2a87575942", "prediction": 51.147812176943006, "confidence": null, "latency_ms": 11.413, "status": 200}
{"timestamp": "2026-12-20T08:44:40.303957+00:00", "endpoint": "/predict/cancel-risk", "model_version": "168411543f0e", "prediction": {"flag": 0, "score": 0.013229227412641166}, "confidence": 0.9867707725873588, "latency_ms": 11.8553, "status": 200}
{"timestamp": "2026-12-20T08:44:40.317040+00:00", "endpoint": "/predict/eta", "model_version": "6f2a87575942", "prediction": 42.45579939531409, "confidence": null, "latency_ms": 11.6319, "status": 200}
{"timestamp": "2026-12-20T08:44:40.328246+00:00", "endpoint": "/predict/cancel-risk", "model_version": "168411543f0e", "prediction": {"flag": 1, "score": 0.1091945258551088}, "confidence": 0.1091945258551088, "latency_ms": 6.8094, "status": 200}
{"timestamp": "2026-12-20T08:44:40.336754+00:00", "endpoint": "/predict/eta", "model_version": "6f2a87575942", "prediction": 63.6259952807866, "confidence": null, "latency_ms": 5.977, "status": 200}
{"timestamp": "2026-12-20T08:44:40.343976+00:00", "endpoint": "/predict/cancel-risk", "model_version": "168411543f0e", "prediction": {"flag": 0, "score": 0.016321966749132572}, "confidence": 0.9836780332508674, "latency_ms": 6.2407, "status": 200}
{"timestamp": "2026-12-20T08:44:40.352488+00:00", "endpoint": "/predict/eta", "model_version": "6f2a87575942", "prediction": 52.139306919016526, "confidence": null, "latency_ms": 6.1145, "status": 200}
{"timestamp": "2026-12-20T08:44:40.360005+00:00", "endpoint": "/predict/cancel-risk", "model_version": "168411543f0e", "prediction": {"flag": 0, "score": 0.040827140328706955}, "confidence": 0.9591728596712931, "latency_ms": 6.3264, "status": 200}
{"timestamp": "2026-12-20T08:44:40.367693+00:00", "endpoint": "/predict/eta", "model_version": "6f2a87575942", "prediction": 46.239442502446714, "confidence": null, "latency_ms": 6.351, "status": 200}
{"timestamp": "2026-12-20T08:44:40.376698+00:00", "endpoint": "/predict/cancel-risk", "model_version": "168411543f0e", "prediction": {"flag": 0, "score": 0.02701394749140752}, "confidence": 0.9729860525085925, "latency_ms": 6.5274, "status": 200}
~~~

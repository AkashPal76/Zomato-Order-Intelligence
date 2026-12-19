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

Every command below was run in order from the repository root and exited 0. Afterwards `git status` showed no change to any generated data file, the experiment log, the ETA and risk pipelines (identical bytes and SHA-256) or the Part A, B, C and E reports. The neural checkpoint was retrained under PyTorch 2.15 in the preceding commit; its test average precision moved from 0.252145 to 0.252158.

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
FINAL Lasso: baseline RMSE=14.749624; test RMSE=4.919567; reduction=66.65%; runs=62; bytes=3492
exit 0
python -m scripts.partB_cancel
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
exit 0
python -m scripts.partB_neural
Parameter counts: 4673 4673
Best epoch 6; stopped 14; reload delta 0.0; bytes 25269
  model  threshold   PR_AUC   recall  precision  cost_INR_per_1000  FP  FN
XGBoost       0.59 0.341070 0.605096   0.230024        5104.515050 318  62
    MLP       0.69 0.252158 0.394904   0.231343        6057.692308 206  95
Recommendation: XGBoost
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
RMSE 4.9196 minutes, MAE 3.5356 minutes, R² 0.8887. At threshold 0.59: average precision 0.34107, precision 0.2300, recall 0.6051, cost INR 5104.52 per 1,000 orders. Demographic parity gap 0.0257; equal opportunity gap 0.1400; selection ratio 0.8564 (not flagged against 0.80).
Distance PSI 0.0030851763832063805 4.894525197166615
         Score               Action  Orders  Orders/1000    INR/1000
        < 0.59            No action    1979   827.341137 3110.367893
0.59 to < 0.78 Confirmation message     312   130.434783 1630.434783
       >= 0.78   Human support call     101    42.224080  363.712375
cancel_mlp.pt 25269 b53c371defd6cbfd8c7bdd63de981e178a8e0bb45c5b9ed28f792176a8f60529
cancel_pipeline.joblib 25212 9f6d0289c058ed81572a435517b88ffe0293609ef8ad94e32fec4ddaabdf5686
eta_pipeline.joblib 3492 8a1e632b185c98d59376f49d635e5388ddbb1718f470f7007dd23bdff722f956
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
python -m uvicorn app.main:app --host 127.0.0.1 --port 65179
GET /health 200 {"status":"ok"}
~~~

200 sequential TestClient requests (100 per prediction route), middleware latency in milliseconds. P99 exposes waits experienced by the slowest customers that an average conceals.

| P50 | P95 | P99 |
| ---: | ---: | ---: |
| 41.210 | 44.786 | 46.524 |

Errors: 0; last 100 cancellation flags: 21.0%.

First 20 records:

~~~jsonl
{"timestamp": "2026-12-17T18:30:37.396598+00:00", "endpoint": "/predict/eta", "model_version": "8a1e632b185c", "prediction": 89.58987539325528, "confidence": null, "latency_ms": 64.0611, "status": 200}
{"timestamp": "2026-12-17T18:30:37.465773+00:00", "endpoint": "/predict/cancel-risk", "model_version": "48309a76b1d5", "prediction": {"flag": 0, "score": 0.2539882957935333}, "confidence": 0.7460117042064667, "latency_ms": 56.8741, "status": 200}
{"timestamp": "2026-12-17T18:30:37.511604+00:00", "endpoint": "/predict/eta", "model_version": "8a1e632b185c", "prediction": 63.78377525591992, "confidence": null, "latency_ms": 40.7626, "status": 200}
{"timestamp": "2026-12-17T18:30:37.568200+00:00", "endpoint": "/predict/cancel-risk", "model_version": "48309a76b1d5", "prediction": {"flag": 0, "score": 0.32562294602394104}, "confidence": 0.674377053976059, "latency_ms": 45.3943, "status": 200}
{"timestamp": "2026-12-17T18:30:37.616615+00:00", "endpoint": "/predict/eta", "model_version": "8a1e632b185c", "prediction": 39.683895056440214, "confidence": null, "latency_ms": 41.9582, "status": 200}
{"timestamp": "2026-12-17T18:30:37.671528+00:00", "endpoint": "/predict/cancel-risk", "model_version": "48309a76b1d5", "prediction": {"flag": 0, "score": 0.342669278383255}, "confidence": 0.657330721616745, "latency_ms": 43.6658, "status": 200}
{"timestamp": "2026-12-17T18:30:37.722011+00:00", "endpoint": "/predict/eta", "model_version": "8a1e632b185c", "prediction": 68.31351451819545, "confidence": null, "latency_ms": 40.8945, "status": 200}
{"timestamp": "2026-12-17T18:30:37.776061+00:00", "endpoint": "/predict/cancel-risk", "model_version": "48309a76b1d5", "prediction": {"flag": 0, "score": 0.577309250831604}, "confidence": 0.422690749168396, "latency_ms": 43.0841, "status": 200}
{"timestamp": "2026-12-17T18:30:37.819994+00:00", "endpoint": "/predict/eta", "model_version": "8a1e632b185c", "prediction": 65.49583748050134, "confidence": null, "latency_ms": 39.1108, "status": 200}
{"timestamp": "2026-12-17T18:30:37.876804+00:00", "endpoint": "/predict/cancel-risk", "model_version": "48309a76b1d5", "prediction": {"flag": 0, "score": 0.5603480935096741}, "confidence": 0.4396519064903259, "latency_ms": 45.9289, "status": 200}
{"timestamp": "2026-12-17T18:30:37.936522+00:00", "endpoint": "/predict/eta", "model_version": "8a1e632b185c", "prediction": 51.147812176943006, "confidence": null, "latency_ms": 46.4193, "status": 200}
{"timestamp": "2026-12-17T18:30:37.991270+00:00", "endpoint": "/predict/cancel-risk", "model_version": "48309a76b1d5", "prediction": {"flag": 0, "score": 0.17585304379463196}, "confidence": 0.824146956205368, "latency_ms": 45.5214, "status": 200}
{"timestamp": "2026-12-17T18:30:38.046080+00:00", "endpoint": "/predict/eta", "model_version": "8a1e632b185c", "prediction": 42.45579939531409, "confidence": null, "latency_ms": 41.7848, "status": 200}
{"timestamp": "2026-12-17T18:30:38.098267+00:00", "endpoint": "/predict/cancel-risk", "model_version": "48309a76b1d5", "prediction": {"flag": 1, "score": 0.6103050112724304}, "confidence": 0.6103050112724304, "latency_ms": 43.4218, "status": 200}
{"timestamp": "2026-12-17T18:30:38.146465+00:00", "endpoint": "/predict/eta", "model_version": "8a1e632b185c", "prediction": 63.6259952807866, "confidence": null, "latency_ms": 39.7798, "status": 200}
{"timestamp": "2026-12-17T18:30:38.199194+00:00", "endpoint": "/predict/cancel-risk", "model_version": "48309a76b1d5", "prediction": {"flag": 0, "score": 0.2054004818201065}, "confidence": 0.7945995181798935, "latency_ms": 43.2056, "status": 200}
{"timestamp": "2026-12-17T18:30:38.248273+00:00", "endpoint": "/predict/eta", "model_version": "8a1e632b185c", "prediction": 52.139306919016526, "confidence": null, "latency_ms": 39.6051, "status": 200}
{"timestamp": "2026-12-17T18:30:38.296735+00:00", "endpoint": "/predict/cancel-risk", "model_version": "48309a76b1d5", "prediction": {"flag": 0, "score": 0.48940309882164}, "confidence": 0.51059690117836, "latency_ms": 41.5663, "status": 200}
{"timestamp": "2026-12-17T18:30:38.348033+00:00", "endpoint": "/predict/eta", "model_version": "8a1e632b185c", "prediction": 46.239442502446714, "confidence": null, "latency_ms": 40.7193, "status": 200}
{"timestamp": "2026-12-17T18:30:38.401130+00:00", "endpoint": "/predict/cancel-risk", "model_version": "48309a76b1d5", "prediction": {"flag": 0, "score": 0.2866657078266144}, "confidence": 0.7133342921733856, "latency_ms": 41.7288, "status": 200}
~~~

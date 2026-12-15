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

## Parts C–E verification (Windows, Python 3.14)

```text
python -m pip install -r requirements.txt
Successfully installed fastapi-0.128.0 uvicorn-0.40.0 pydantic-2.12.5 httpx-0.28.1
PYTHONPATH=. python scripts/partC_intelligence.py
Part C complete: K=3, item RMSE=0.7976, anomaly rows=3
PYTHONPATH=. python scripts/partD_build_index.py
collection count: 18
PYTHONPATH=. python scripts/partD_support.py
Part D complete: triage accuracy=0.8600, golden=16, oos=8
PYTHONPATH=. python tests/api_checks.py
API checks passed: health, predictions, 422 validation, injection refusal
PYTHONPATH=. python -m mlops.pipeline_gates
DATA_QUALITY PASS []
MODEL PASS: artefacts present; OUTPUT PASS: ETA positive and labels binary
```

The Dockerfile is provided for the same API command; Docker Engine was not available in this environment, so image build/run was not executed. Prediction logs are intentionally gitignored.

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

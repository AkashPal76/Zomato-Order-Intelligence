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

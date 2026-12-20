"""Supplementary, deployment-style checks of the Part B protocol.

The graded models keep the brief's protocol: the Part A random split
stratified on ``cancelled`` (seed 42), cross-validation on the training set
and the cost threshold from out-of-fold predictions. This script asks how
those choices hold up when the future is genuinely unseen:

1. Chronological split of all cleaned orders by ``order_ts``: the first
   60 percent fit the models, the next 20 percent are a validation period,
   and the last 20 percent are a test period touched only for final numbers.
2. Model, calibration method and cost threshold are all chosen on the
   validation period, never on the test period.
3. Calibration (Platt or isotonic) is fitted with cross-validation inside the
   fit period, before the cost threshold is applied.

Nothing here changes the saved models or the graded reports.
Run: ``python -m scripts.deployment_validation``.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    mean_squared_error,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

from src.artifacts import load_pipeline
from src.feature_schema import check_features
from src.features import CAT, NUM, make_pipeline

COST_FN, COST_FP = 120, 15
GRID = np.arange(5, 96) / 100
REPORT = Path("reports/deployment_validation.md")


def cost(y, p, t):
    flag = p >= t
    fn = int(((y == 1) & ~flag).sum())
    fp = int(((y == 0) & flag).sum())
    return 1000 * (COST_FN * fn + COST_FP * fp) / len(y), fn, fp


def best_threshold(y, p):
    costs = [cost(y, p, t)[0] for t in GRID]
    return float(GRID[int(np.argmin(costs))])  # argmin keeps the lowest on ties


def ece(y, p, bins=10):
    """Expected calibration error over equal-count probability bins."""
    order = np.argsort(p)
    total = 0.0
    for chunk in np.array_split(order, bins):
        total += len(chunk) * abs(p[chunk].mean() - y[chunk].mean())
    return total / len(y)


def candidates(labels):
    # Same configurations as scripts/partB_cancel.py.
    weight = (labels == 0).sum() / (labels == 1).sum()
    return {
        "Logistic": make_pipeline(LogisticRegression(), None, linear=True),
        "XGBoost": make_pipeline(
            XGBClassifier(
                n_estimators=100,
                max_depth=3,
                learning_rate=0.05,
                scale_pos_weight=weight,
                random_state=42,
                n_jobs=2,
            ),
            None,
        ),
    }


def chronological():
    data = pd.concat(
        [pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")],
        ignore_index=True,
    )
    data["order_ts"] = pd.to_datetime(data.order_ts)
    data = data.sort_values(["order_ts", "order_id"], kind="mergesort")
    data = data.reset_index(drop=True)
    a, b = int(0.6 * len(data)), int(0.8 * len(data))
    return data.iloc[:a], data.iloc[a:b], data.iloc[b:]


def main():
    check_features(NUM + CAT)
    fit, val, test = chronological()
    periods = pd.DataFrame(
        [
            dict(
                period=name,
                orders=len(part),
                first=part.order_ts.min(),
                last=part.order_ts.max(),
                cancel_rate=part.cancelled.mean(),
            )
            for name, part in [("fit", fit), ("validation", val), ("test", test)]
        ]
    )
    assert fit.order_ts.max() <= val.order_ts.min() <= test.order_ts.min()

    # ETA: the selected Lasso configuration, refitted on the fit period.
    eta = clone(load_pipeline(Path("models/eta_pipeline.joblib")))
    eta.fit(fit, fit.delivery_time_min)
    eta_rows = []
    for name, part in [("validation", val), ("test", test)]:
        pred = eta.predict(part)
        eta_rows.append(
            dict(
                period=name,
                RMSE=mean_squared_error(part.delivery_time_min, pred) ** 0.5,
                baseline_RMSE=mean_squared_error(
                    part.delivery_time_min,
                    np.full(len(part), fit.delivery_time_min.mean()),
                )
                ** 0.5,
            )
        )

    # Cancellation: choose model, calibration and threshold on validation.
    y_fit, y_val, y_test = (p.cancelled.to_numpy() for p in (fit, val, test))
    folds = StratifiedKFold(5, shuffle=True, random_state=42)
    rows, fitted = [], {}
    for name, pipe in candidates(y_fit).items():
        for method in ["none", "sigmoid", "isotonic"]:
            if method == "none":
                model = clone(pipe).fit(fit, y_fit)
            else:
                model = CalibratedClassifierCV(
                    clone(pipe), method=method, cv=folds
                ).fit(fit, y_fit)
            p = model.predict_proba(val)[:, 1]
            t = best_threshold(y_val, p)
            rows.append(
                dict(
                    model=name,
                    calibration=method,
                    val_AP=average_precision_score(y_val, p),
                    val_Brier=brier_score_loss(y_val, p),
                    val_ECE=ece(y_val, p),
                    val_threshold=t,
                    val_cost=cost(y_val, p, t)[0],
                )
            )
            fitted[name, method] = model
    selection = pd.DataFrame(rows)
    # Model by validation AP (ranking quality), then calibration by Brier.
    best_model = (
        selection[selection.calibration == "none"]
        .sort_values("val_AP", ascending=False)
        .model.iloc[0]
    )
    pool = selection[selection.model == best_model]
    chosen = pool.sort_values("val_Brier").iloc[0]
    method, threshold = chosen.calibration, float(chosen.val_threshold)

    graded = json.loads(Path("models/cancel_threshold.json").read_text())
    final_rows = []
    for label, key, t in [
        ("chosen (validation-selected)", (best_model, method), threshold),
        ("same model, uncalibrated", (best_model, "none"), float(
            pool[pool.calibration == "none"].val_threshold.iloc[0]
        )),
        (
            "same model, calibrated, decision-theory threshold",
            (best_model, method),
            COST_FP / (COST_FP + COST_FN),
        ),
        (
            f"graded rule ({graded['model']}, threshold from Part B)",
            (graded["model"], "none"),
            float(graded["threshold"]),
        ),
    ]:
        p = fitted[key].predict_proba(test)[:, 1]
        c, fn, fp = cost(y_test, p, t)
        final_rows.append(
            dict(
                variant=label,
                calibration=key[1],
                threshold=t,
                test_AP=average_precision_score(y_test, p),
                test_ROC_AUC=roc_auc_score(y_test, p),
                test_Brier=brier_score_loss(y_test, p),
                test_ECE=ece(y_test, p),
                FN=fn,
                FP=fp,
                test_cost=c,
            )
        )
    final = pd.DataFrame(final_rows)

    fmt = dict(floatfmt=".4f", index=False)
    report = [
        "# Deployment-style validation (supplementary)",
        "Generated by `python -m scripts.deployment_validation`. The graded Part B "
        "models and reports keep the brief's random stratified split; this check "
        "re-runs the selected configurations on a chronological split and chooses "
        "model, calibration and threshold on a separate validation period. "
        "Nothing here changes a saved model.",
        "## Periods",
        periods.to_markdown(**fmt),
        "## ETA (selected Lasso configuration, refitted on the fit period)",
        pd.DataFrame(eta_rows).to_markdown(**fmt),
        "## Cancellation risk: choices made on the validation period",
        selection.to_markdown(**fmt),
        f"Model chosen by validation average precision: **{best_model}**. "
        f"Calibration chosen by validation Brier score: **{method}**. "
        f"Cost threshold chosen on validation: **{threshold:.2f}**. "
        f"Calibrators are fitted with stratified 5-fold cross-validation inside "
        f"the fit period, so the validation period stays unseen until selection.",
        "## Test period, after every choice was fixed",
        final.to_markdown(**fmt),
        f"For calibrated probabilities the cost-minimising rule is to flag when "
        f"p ≥ 15 / (15 + 120) = {COST_FP / (COST_FP + COST_FN):.4f}; the last "
        f"row applies that rule without any tuning. Platt and isotonic scaling "
        f"are monotone, so ranking metrics (AP, ROC AUC) can only change through "
        f"ties and cross-fitting; calibration mainly makes the probabilities and "
        f"the threshold interpretable.",
    ]
    REPORT.write_text("\n\n".join(report) + "\n", encoding="utf-8")
    print(periods.to_string(index=False))
    print(pd.DataFrame(eta_rows).to_string(index=False))
    print(selection.to_string(index=False))
    print(final.to_string(index=False))
    print(f"Saved {REPORT}")


if __name__ == "__main__":
    main()

"""Release checks against the actual fitted transformations and held-out outputs."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, root_mean_squared_error

from src.artifacts import load_pipeline
from src.features import CAT, NUM


def data_quality(train, pipelines, min_share=0.05):
    reasons = []
    y = train.cancelled
    if set(y.unique()) != {0, 1}:
        reasons.append("target must contain both binary classes only")
    if y.value_counts(normalize=True).min() < min_share:
        reasons.append(f"minority share below {min_share}")
    for key in ["eta", "cancel"]:
        model = pipelines[key]
        # 15 numeric columns plus 21 one-hot levels; linear models drop the
        # first level of each of the five categorical columns.
        encoder = model[1].named_transformers_["cat"][-1]
        width = 31 if encoder.drop is not None else 36
        features = model[0].transform(train)
        if list(features) != NUM + CAT:
            reasons.append(key + " unexpected feature schema")
        for column in features:
            if features[column].nunique() <= 1:
                reasons.append(f"{key} constant feature: {column}")
        x = model[1].transform(features)
        if x.shape != (len(train), width):
            reasons.append(f"{key} expected {width} columns; got {x.shape[1]}")
        if not np.isfinite(x).all():
            reasons.append(key + " non-finite post-imputation")
        if np.any(np.ptp(x, axis=0) == 0):
            reasons.append(key + " constant transformed feature")
    return not reasons, reasons


def model_gate(train, test, eta, p):
    reasons = []
    baseline = root_mean_squared_error(
        test.delivery_time_min, np.full(len(test), train.delivery_time_min.mean())
    )
    if not np.isfinite(eta).all():
        reasons.append("non-finite ETA")
    else:
        score = root_mean_squared_error(test.delivery_time_min, eta)
        print(f"ETA RMSE {score:.6f}, baseline {baseline:.6f}")
        if score > 0.7 * baseline:
            reasons.append("ETA improvement below 30%")
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        reasons.append("invalid cancellation probabilities")
    else:
        ap = average_precision_score(test.cancelled, p)
        print(f"AP {ap:.6f}, minimum {2 * test.cancelled.mean():.6f}")
        if ap < 2 * test.cancelled.mean():
            reasons.append("AP below twice prevalence")
    return not reasons, reasons


def output_gate(eta, labels):
    reasons = []
    if not np.all(np.isfinite(eta) & (eta > 0)):
        reasons.append("ETA not finite and positive")
    if not np.isin(labels, [0, 1]).all():
        reasons.append("non-binary flag")
    return not reasons, reasons


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fail-demo", action="store_true")
    parser.add_argument("--min-share", type=float, default=0.05)
    args = parser.parse_args()
    train = pd.read_csv("data/train.csv")
    test = pd.read_csv("data/test.csv")
    if args.fail_demo:
        train = train.assign(items=1)
    pipelines = {
        n: load_pipeline(f"models/{n}_pipeline.joblib") for n in ["eta", "cancel"]
    }
    threshold = json.loads(Path("models/cancel_threshold.json").read_text())[
        "threshold"
    ]
    eta = pipelines["eta"].predict(test)
    p = pipelines["cancel"].predict_proba(test)[:, 1]
    checks = {
        "DATA": data_quality(train, pipelines, args.min_share),
        "MODEL": model_gate(train, test, eta, p),
        "OUTPUT": output_gate(eta, (p >= threshold).astype(int)),
    }
    for name, (ok, why) in checks.items():
        print(name, "PASS" if ok else "FAIL " + ", ".join(why))
    return int(not all(ok for ok, _ in checks.values()))


if __name__ == "__main__":
    raise SystemExit(main())

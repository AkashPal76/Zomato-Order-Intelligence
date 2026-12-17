"""Generate the deployment review and model cards from the shipped artifacts."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    mean_absolute_error,
    r2_score,
    root_mean_squared_error,
)

from mlops.drift import compare, shifted
from src.artifacts import load_pipeline


def table(df):
    return df.astype(object).where(df.notna(), None).to_markdown(index=False, floatfmt=".6g", missingval="—")


def save(path, *parts):
    Path(path).write_text("\n\n".join(parts) + "\n", encoding="utf8")


def fairness(test, flags):
    rows = []
    for city, g in test.groupby("city"):
        selected = flags[g.index]
        tn, fp, fn, tp = confusion_matrix(g.cancelled, selected, labels=[0, 1]).ravel()
        rows.append(
            [
                city,
                len(g),
                tp + fn,
                selected.mean(),
                tp / max(1, tp + fn),
                fp / max(1, fp + tn),
                tp / max(1, tp + fp),
            ]
        )
    return pd.DataFrame(
        rows,
        columns=["City", "Orders", "Positives", "Selection", "TPR", "FPR", "Precision"],
    )


def oversight(test, p, rule):
    sweep = pd.read_csv("reports/cancel_cost_sweep.csv")
    low = rule["threshold"]
    assert np.isclose(sweep.loc[sweep.cost.idxmin(), "threshold"], low)
    # Reserve calls for scores with at least 35% training OOF precision.
    high = sweep.loc[
        (sweep.threshold > low) & (sweep.precision >= 0.35), "threshold"
    ].min()
    assert np.isfinite(high)
    rows = []
    for label, action, mask in [
        (f"< {low}", "No action", p < low),
        (f"{low} to < {high}", "Confirmation message", (p >= low) & (p < high)),
        (f">= {high}", "Human support call", p >= high),
    ]:
        n = int(mask.sum())
        positives = int(test.cancelled[mask].sum())
        cost = (
            positives * rule["cost_fn"]
            if action == "No action"
            else (n - positives) * rule["cost_fp"]
        )
        rows.append([label, action, n, 1000 * n / len(test), 1000 * cost / len(test)])
    assert sum(row[2] for row in rows) == len(test)
    return pd.DataFrame(
        rows, columns=["Score", "Action", "Orders", "Orders/1000", "INR/1000"]
    )


def main():
    train = pd.read_csv("data/train.csv")
    test = pd.read_csv("data/test.csv")
    rule = json.loads(Path("models/cancel_threshold.json").read_text())
    eta = load_pipeline("models/eta_pipeline.joblib").predict(test)
    p = load_pipeline("models/cancel_pipeline.joblib").predict_proba(test)[:, 1]
    flags = p >= rule["threshold"]
    city = fairness(test, flags)
    bands = oversight(test, p, rule)
    ratio = city.Selection.min() / city.Selection.max()
    gaps = f"Demographic parity gap {np.ptp(city.Selection.to_numpy()):.4f}; equal opportunity gap {np.ptp(city.TPR.to_numpy()):.4f}; selection ratio {ratio:.4f} ({'flagged' if ratio < 0.8 else 'not flagged'} against 0.80)."
    caveat = f"Selection is lowest in {city.loc[city.Selection.idxmin(), 'City']} and highest in {city.loc[city.Selection.idxmax(), 'City']}. With only {city.Positives.min()}–{city.Positives.max()} positives per city, a few errors can move recall substantially. Review false positives with local teams and trial a second human check before calls. This limits unnecessary contact but increases workload and may delay useful interventions."
    actual = test.delivery_time_min
    stats = f"RMSE {root_mean_squared_error(actual, eta):.4f} minutes, MAE {mean_absolute_error(actual, eta):.4f} minutes, R² {r2_score(actual, eta):.4f}."
    dist = (
        pd.cut(
            test.distance_km,
            [-np.inf, 3, 7, np.inf],
            labels=["≤3 km", "3–7 km", ">7 km"],
        )
        .astype(object)
        .fillna("Missing")
    )
    segments = pd.DataFrame(
        [
            [name, len(g), root_mean_squared_error(actual[g.index], eta[g.index])]
            for field in [test.city, dist]
            for name, g in test.groupby(field)
        ],
        columns=["Segment", "Orders", "RMSE minutes"],
    )
    data = f"Trained on {len(train)} synthetic orders from January–April 2026; evaluated on {len(test)} stratified holdout orders. The saved pipeline derives restaurant counts from training only. Preparation estimates and dispatch load must be available at checkout. No post-order outcomes are inputs."
    save(
        "docs/model_card_eta.md",
        "# ETA · Lasso",
        "Estimate delivery minutes at checkout, not rider performance.",
        data,
        stats,
        table(segments),
        "Distance imputation hides route variation. Show a wider window for long or missing routes, audit errors by city, and never penalise riders for uncertain forecasts. Synthetic performance does not establish live reliability.",
    )
    tn, fp, fn, tp = confusion_matrix(test.cancelled, flags).ravel()
    risk = f"At threshold {rule['threshold']}: average precision {average_precision_score(test.cancelled, p):.5f}, precision {tp / (tp + fp):.4f}, recall {tp / (tp + fn):.4f}, cost INR {bands['INR/1000'].sum():.2f} per 1,000 orders."
    save(
        "docs/model_card_cancel_risk.md",
        f"# Cancellation risk · {rule['model']}",
        "Prioritise confirmation at order time. Never deny service automatically. Class weighting means scores are not calibrated probabilities.",
        data,
        risk,
        table(city),
        gaps,
        caveat,
    )
    altered = shifted(test)
    base = compare(train, test)
    drift = compare(train, altered)
    assert (
        base.PSI.max() <= 0.2
        and drift.set_index("feature").loc["distance_km", "PSI"] > 0.2
    )
    assert base.set_index("feature").loc["promo_used", "bins"] == 1
    output = [
        "# Serving and responsible AI",
        "## Service and release",
        "GET / welcomes clients, /health checks liveness and /info lists models, versions and inputs. POST /predict/eta and /predict/cancel-risk use the fitted pipelines; /support/ask applies input, similarity and response checks. Missing indexes produce a refusal. See [verification](../docs/verification_log.md) for API parity, deliberate failure and measured latency.",
        "The training gate checks binary labels, minority share, constant features, encoded widths and finite post-imputation values. A configurable 5% floor tolerates natural rarity while detecting sudden label loss. Release requires at least 30% ETA improvement, AP at least twice prevalence, valid probabilities, positive ETA and binary flags.",
        stats,
        risk,
        "## Monitoring",
        "Each worker counts requests and errors, keeps the last 100 successful risk flags and the last 10,000 middleware latencies. Confidence is the score for the selected class (not calibrated), top similarity for support, or null for errors and ETA without a fitted interval.",
        "## Drift",
        "All six numeric inputs are model features. KS ignores missing numeric values. PSI uses distinct reference decile edges with open tails and substitutes 0.0001 only for empty shares. A single promo bin cannot detect changes; check KS too. Weather uses clear, rain, heavy_rain and missing; KS is not applicable.",
        f"Reference missing weather: {train.weather.isna().sum()}; test: {test.weather.isna().sum()}. PSI below 0.1 means no drift, 0.1 through 0.2 means monitor, above 0.2 is significant.",
        "### Original holdout",
        table(base),
        f"### Stress test: +4 km; heavy rain from {test.weather.eq('heavy_rain').sum()} to {altered.weather.eq('heavy_rain').sum()} rows",
        "Sample non-heavy rows including missing weather without replacement, seed 42.",
        table(drift),
        "Investigate significant drift immediately or monitoring-level drift over two windows, checking first for broken instrumentation. Retrain on recent labelled data if degradation persists, and release only after the quality, model, output and fairness reviews pass.",
        "## City fairness",
        table(city),
        gaps,
        caveat,
        "## Human oversight",
        "The first cutoff minimises training out-of-fold cost. The call cutoff is the first higher sweep value reaching 35% out-of-fold precision, a proposed workload rule. Test volumes below use the original INR 120 missed-cancellation and INR 15 unnecessary-contact costs as a proxy for both channels; actual messaging and staffing costs require a pilot. A customer can decline contact without losing the order.",
        table(bands),
        "## Privacy",
        Path("docs/privacy.md").read_text(encoding="utf8").strip(),
    ]
    save("reports/partE_serving_and_responsible_ai.md", *output)
    print(stats, risk, gaps)
    print("Distance PSI", base.PSI.iloc[2], drift.PSI.iloc[2])
    print(bands.to_string(index=False))
    for path in sorted(Path("models").glob("*")):
        if path.suffix in {".joblib", ".pt"}:
            assert path.stat().st_size < 25000000
            print(
                path.name,
                path.stat().st_size,
                hashlib.sha256(path.read_bytes()).hexdigest(),
            )


if __name__ == "__main__":
    main()

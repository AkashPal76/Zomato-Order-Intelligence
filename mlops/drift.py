import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

NUM = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "promo_used",
]
CATEGORIES = ["clear", "rain", "heavy_rain", "missing"]


def divergence(ref, actual):
    def shares(counts):
        p = np.asarray(counts, dtype=float) / sum(counts)
        return np.where(p == 0, 1e-4, p)

    e, a = shares(ref), shares(actual)
    return float(((a - e) * np.log(a / e)).sum())


def psi(ref, actual, bins=10):
    edges = np.unique(np.quantile(ref.dropna(), np.linspace(0, 1, bins + 1)))
    # Open tails keep shifted values beyond the training extrema.
    cuts = np.r_[-np.inf, edges[1:-1], np.inf]
    return divergence(*[np.histogram(x.dropna(), cuts)[0] for x in [ref, actual]]), len(
        cuts
    ) - 1


def compare(ref, actual):
    rows = []
    for c in NUM:
        p, n = psi(ref[c], actual[c])
        ks = ks_2samp(ref[c].dropna(), actual[c].dropna())
        rows.append([c, n, ks.statistic, ks.pvalue, p])
    counts = [
        x.weather.fillna("missing").value_counts().reindex(CATEGORIES, fill_value=0)
        for x in (ref, actual)
    ]
    rows.append(["weather", 4, None, None, divergence(*counts)])
    df = pd.DataFrame(rows, columns=["feature", "bins", "KS", "p", "PSI"])
    df["status"] = np.select(
        [df.PSI < 0.1, df.PSI <= 0.2],
        ["no drift", "monitor"],
        default="significant drift",
    )
    return df


def shifted(test):
    result = test.copy()
    result.distance_km += 4
    heavy = result.weather.eq("heavy_rain").fillna(False)
    target = round(len(test) * 0.25)
    ids = np.random.default_rng(42).choice(
        test.index[~heavy], target - int(heavy.sum()), replace=False
    )
    result.loc[ids, "weather"] = "heavy_rain"
    assert result.weather.eq("heavy_rain").sum() == target
    return result

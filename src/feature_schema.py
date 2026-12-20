"""When each order column becomes known, relative to the checkout prediction.

The ETA and cancellation-risk models run at checkout, when ``order_ts`` is
recorded. A column may feed a model only if its value is known at or before
that moment. ``check_features`` enforces this for every model input, so a new
feature fails loudly until its availability is declared here.
"""

import pandas as pd

PREDICTION_POINT = "checkout"

# Ordered stages of an order's life. Lower numbers are known earlier.
STAGES = {
    "before_order": 0,  # reference data: restaurant lookup, history in training rows
    "checkout": 1,  # captured when the order is placed (order_ts)
    "after_dispatch": 2,
    "after_delivery": 3,
    "after_outcome": 4,  # refunds and labels recorded once the order is closed
}

# Raw columns of data/orders.csv and the lookup tables.
RAW = {
    "order_id": ("checkout", "identifier, not predictive; excluded"),
    "customer_id": ("before_order", "identifier; excluded to avoid memorising customers"),
    "restaurant_id": ("before_order", "join key and frequency source"),
    "order_ts": ("checkout", "timestamp of the prediction itself"),
    "city": ("checkout", "delivery address city"),
    "items": ("checkout", "basket contents"),
    "order_value_inr": ("checkout", "basket total"),
    "distance_km": ("checkout", "restaurant-to-address distance from the map"),
    "prep_time_min": ("checkout", "restaurant's quoted preparation estimate"),
    "rider_load": ("checkout", "orders assigned to the candidate rider at dispatch planning"),
    "weather": ("checkout", "weather feed at order time"),
    "payment_mode": ("checkout", "chosen at payment"),
    "promo_used": ("checkout", "applied at payment"),
    "delivery_time_min": ("after_delivery", "ETA target"),
    "cancelled": ("after_outcome", "cancellation target"),
    "refund_issued": ("after_outcome", "recorded after the outcome"),
    "is_value_outlier": ("before_order", "flag from training fences (Part A)"),
    "rating": ("before_order", "restaurant lookup"),
    "avg_prep_min": ("before_order", "restaurant lookup"),
    "price_tier": ("before_order", "restaurant lookup"),
    "cuisine": ("before_order", "restaurant lookup"),
}

# Engineered model inputs and the raw columns each is built from.
DERIVED = {
    "hour": ["order_ts"],
    "peak_hour": ["order_ts"],
    "hour_sin": ["order_ts"],
    "hour_cos": ["order_ts"],
    "restaurant_frequency": ["restaurant_id"],
    "distance_rain": ["distance_km", "weather"],
    "distance_band": ["distance_km"],
}

TARGETS = {"delivery_time_min", "cancelled", "refund_issued"}


def known_at(column):
    """Latest stage among a feature's sources; raises for undeclared columns."""
    sources = DERIVED.get(column, [column])
    missing = [s for s in sources if s not in RAW]
    if missing:
        raise KeyError(f"Undeclared feature source: {missing}")
    return max(sources, key=lambda s: STAGES[RAW[s][0]])


def check_features(columns, at=PREDICTION_POINT):
    """Raise if any feature depends on a column unknown at the prediction point."""
    late = {}
    for column in columns:
        source = known_at(column)
        if STAGES[RAW[source][0]] > STAGES[at] or source in TARGETS:
            late[column] = RAW[source][0]
    if late:
        raise ValueError(f"Features unavailable at {at}: {late}")
    return True


def table(columns):
    """Markdown-ready availability table for the given model inputs."""
    rows = []
    for column in columns:
        source = known_at(column)
        rows.append(
            dict(
                feature=column,
                sources=", ".join(DERIVED.get(column, [column])),
                known_at=RAW[source][0],
            )
        )
    return pd.DataFrame(rows)

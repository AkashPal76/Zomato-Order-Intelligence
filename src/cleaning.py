import pandas as pd

MISSING = ["distance_km", "prep_time_min", "rider_load", "weather"]

def snapshot(label, df):
    return [label, len(df), int(df[MISSING].isna().sum().sum())]

def clean_orders(df):
    df = df.copy()
    audit = [snapshot("Raw", df)]
    df = df.drop_duplicates().copy()
    audit.append(snapshot("1. Deduplicate", df))
    df["city"] = df.city.str.strip().str.title().replace("Bangalore", "Bengaluru")
    df["weather"] = df.weather.replace("NA", pd.NA)
    audit.append(snapshot("2. Standardise strings", df))
    df["order_value_inr"] = df.order_value_inr.astype(str).str.replace(r"INR|,|\s", "", regex=True).astype(float)
    dates = df.order_ts
    year_first = dates.str.match(r"^\d{4}-")
    df["order_ts"] = pd.to_datetime(dates.where(year_first), format="%Y-%m-%d %H:%M").fillna(pd.to_datetime(dates.where(~year_first), format="%d/%m/%Y %H:%M"))
    audit.append(snapshot("3. Correct types", df))
    df = df.loc[df["items"] > 0].copy()
    df = df.loc[df.distance_km.isna() | (df.distance_km >= 0)].copy()
    audit.append(snapshot("4. Remove impossible values", df))
    assert not df.duplicated().any()
    assert set(df.city) == {"Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"}
    assert df["items"].ge(1).all() and df.distance_km.dropna().gt(0).all()
    assert df.order_ts.between("2026-01-01", "2026-04-30 23:59").all()
    assert pd.api.types.is_numeric_dtype(df.order_value_inr)
    df.attrs["audit"] = audit
    return df

def flag_outliers(train, test):
    q1, q3 = train.order_value_inr.quantile([.25, .75])
    lo, hi = q1 - 1.5*(q3-q1), q3 + 1.5*(q3-q1)
    def flag(df):
        df = df.copy()
        df["is_value_outlier"] = (~df.order_value_inr.between(lo, hi)).astype(int)
        return df
    return flag(train), flag(test)

def impute_train_test(train, test):
    values = {c: train[c].median() for c in MISSING[:-1]}
    values["weather"] = train.weather.mode().iloc[0]
    train, test = train.fillna(values), test.fillna(values)
    assert not train.isna().any().any() and not test.isna().any().any()
    return train, test

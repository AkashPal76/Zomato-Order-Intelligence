"""Order-time feature engineering shared by ETA and future classifiers."""
from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

NUM = ['items','order_value_inr','distance_km','prep_time_min','rider_load','promo_used','hour','peak_hour','hour_sin','hour_cos','restaurant_frequency','distance_rain','rating','avg_prep_min','price_tier']
CAT = ['city','weather','payment_mode','cuisine','distance_band']

@lru_cache(maxsize=1)
def restaurants():
    """Read the restaurant lookup once per process; merge() never mutates it."""
    return pd.read_csv('data/restaurants.csv')


def build_features(df, freq_counts):
    df = df.copy()
    df = df.merge(restaurants(), on='restaurant_id', how='left', validate='many_to_one')
    df['hour'] = pd.to_datetime(df.order_ts).dt.hour
    df['peak_hour'] = df.hour.between(19,21).astype(int)
    df['hour_sin'] = np.sin(2*np.pi*df.hour/24)
    df['hour_cos'] = np.cos(2*np.pi*df.hour/24)
    df['restaurant_frequency'] = df.restaurant_id.map(freq_counts).fillna(0)
    df['distance_rain'] = df.distance_km * df.weather.isin(['rain','heavy_rain']).astype(int)
    df['distance_band'] = pd.cut(df.distance_km, [-np.inf,3,7,np.inf], labels=['short','medium','long']).astype(object)
    return df[NUM+CAT]

def make_pipeline(model, freq_counts, linear=False):
    pre = ColumnTransformer([
        ('num', Pipeline([('impute',SimpleImputer(strategy='median')),('scale',StandardScaler())]), NUM),
        ('cat', Pipeline([('impute',SimpleImputer(strategy='most_frequent')),('encode',OneHotEncoder(drop='first' if linear else None,handle_unknown='ignore',sparse_output=False))]), CAT)])
    return Pipeline([('features',FunctionTransformer(build_features,kw_args={'freq_counts':freq_counts})),('preprocess',pre),('model',model)])

# ETA regression report

Target: delivery_time_min; supervised regression; RMSE in minutes. Baseline predicts training mean. Baseline test RMSE: 14.749624. Final model: Lasso; test RMSE: 4.919567; MAE: 3.535619; R2: 0.888743. Reduction: 66.65%; 30% criterion met.

## Leakage register
| Excluded column | Reason |
|---|---|
| order_id | Identifier |
| customer_id | Identifier, not used |
| restaurant_id | Raw ID replaced by training frequency and restaurant attributes |
| order_ts | Replaced by time features |
| delivery_time_min | Target |
| cancelled | Future outcome |
| refund_issued | Future outcome |
| is_value_outlier | Redundant derived flag |

Assume prep_time_min is a kitchen estimate available at prediction time, and rider_load is a live dispatch snapshot; if unavailable in production these assumptions must be revisited. Training-only frequency counts use no target and are fixed across CV. Imputation, scaling and encoding fit inside each fold. Linear models drop first dummy. Selection uses minimum 5-fold training CV RMSE; fixed 80/20 ETA validation is diagnostic, test is reserved for final reporting.

Omitted categorical baselines: Bengaluru, clear, card, Biryani, long

## Linear coefficients
Design rank: 32/32. Numeric coefficients are minutes per one training standard deviation; categorical coefficients are differences from the omitted category.
| feature                 |   minutes |
|:------------------------|----------:|
| cat__weather_heavy_rain |  14.08171 |
| num__distance_km        |  10.99218 |
| cat__weather_rain       |   6.01340 |

## KNN CV results
| params_json                |   cv_rmse_mean |   cv_rmse_std |   val_rmse |
|:---------------------------|---------------:|--------------:|-----------:|
| {"model__n_neighbors": 3}  |        7.64929 |       0.19377 |    7.71850 |
| {"model__n_neighbors": 5}  |        7.26512 |       0.20173 |    7.25140 |
| {"model__n_neighbors": 7}  |        7.07820 |       0.21397 |    7.07654 |
| {"model__n_neighbors": 9}  |        6.97195 |       0.20851 |    6.97494 |
| {"model__n_neighbors": 11} |        6.92264 |       0.20874 |    6.93218 |
| {"model__n_neighbors": 13} |        6.92837 |       0.20974 |    6.94372 |
| {"model__n_neighbors": 15} |        6.93138 |       0.22166 |    6.92298 |
| {"model__n_neighbors": 17} |        6.93057 |       0.22127 |    6.88511 |
| {"model__n_neighbors": 19} |        6.92254 |       0.22339 |    6.83856 |
| {"model__n_neighbors": 21} |        6.94314 |       0.21260 |    6.85567 |
| {"model__n_neighbors": 23} |        6.96145 |       0.21734 |    6.87311 |
| {"model__n_neighbors": 25} |        6.98012 |       0.22850 |    6.88123 |
| {"model__n_neighbors": 27} |        7.00409 |       0.23285 |    6.91044 |
| {"model__n_neighbors": 29} |        7.01954 |       0.23378 |    6.92363 |
| {"model__n_neighbors": 31} |        7.04262 |       0.23033 |    6.94827 |

## Ridge CV results
| params_json                             |   cv_rmse_mean |   cv_rmse_std |   val_rmse |
|:----------------------------------------|---------------:|--------------:|-----------:|
| {"model__alpha": 0.0001}                |        4.79337 |       0.14690 |    4.78724 |
| {"model__alpha": 0.0007196856730011522} |        4.79337 |       0.14690 |    4.78724 |
| {"model__alpha": 0.005179474679231213}  |        4.79337 |       0.14690 |    4.78723 |
| {"model__alpha": 0.03727593720314938}   |        4.79337 |       0.14690 |    4.78722 |
| {"model__alpha": 0.2682695795279725}    |        4.79336 |       0.14693 |    4.78712 |
| {"model__alpha": 1.9306977288832496}    |        4.79335 |       0.14718 |    4.78647 |
| {"model__alpha": 13.89495494373136}     |        4.79547 |       0.14889 |    4.78416 |
| {"model__alpha": 100.0}                 |        4.86453 |       0.15842 |    4.82991 |

## Lasso CV results
| params_json                             |   cv_rmse_mean |   cv_rmse_std |   val_rmse |
|:----------------------------------------|---------------:|--------------:|-----------:|
| {"model__alpha": 0.0001}                |        4.79331 |       0.14691 |    4.78712 |
| {"model__alpha": 0.0007196856730011522} |        4.79301 |       0.14707 |    4.78639 |
| {"model__alpha": 0.005179474679231213}  |        4.79176 |       0.14793 |    4.78213 |
| {"model__alpha": 0.03727593720314938}   |        4.79678 |       0.15123 |    4.77614 |
| {"model__alpha": 0.2682695795279725}    |        5.15315 |       0.17461 |    5.10188 |
| {"model__alpha": 1.9306977288832496}    |        6.93395 |       0.16297 |    6.96834 |
| {"model__alpha": 13.89495494373136}     |       14.55510 |       0.29125 |   14.30930 |
| {"model__alpha": 100.0}                 |       14.55510 |       0.29125 |   14.30930 |

## ElasticNet CV results
| params_json                             |   cv_rmse_mean |   cv_rmse_std |   val_rmse |
|:----------------------------------------|---------------:|--------------:|-----------:|
| {"model__alpha": 0.0001}                |        4.79333 |       0.14696 |    4.78702 |
| {"model__alpha": 0.0007196856730011522} |        4.79321 |       0.14738 |    4.78578 |
| {"model__alpha": 0.005179474679231213}  |        4.79750 |       0.15021 |    4.78277 |
| {"model__alpha": 0.03727593720314938}   |        4.92299 |       0.16384 |    4.87622 |
| {"model__alpha": 0.2682695795279725}    |        5.59059 |       0.17041 |    5.49452 |
| {"model__alpha": 1.9306977288832496}    |        8.75205 |       0.21105 |    8.60509 |
| {"model__alpha": 13.89495494373136}     |       14.12320 |       0.28517 |   13.89824 |
| {"model__alpha": 100.0}                 |       14.55510 |       0.29125 |   14.30930 |

## Regularisation interpretation
Lasso zero coefficients (4): num__hour_sin, num__hour_cos, cat__city_Mumbai, cat__cuisine_Pizza. L1 has a corner at zero, permitting exact zeros; L2 smoothly shrinks coefficients. A zero dummy indicates no fitted difference from its baseline.

## Forest diagnostics
OOB R2: 0.847168; validation R2: 0.845807.
| feature            |   impurity |
|:-------------------|-----------:|
| num__distance_km   |    0.71300 |
| num__prep_time_min |    0.14969 |
| num__distance_rain |    0.05826 |
| num__peak_hour     |    0.01941 |
| cat__weather_clear |    0.01819 |

| feature            |   permutation |
|:-------------------|--------------:|
| num__distance_km   |       9.99682 |
| num__prep_time_min |       3.30797 |
| num__distance_rain |       1.50290 |
| num__peak_hour     |       0.53476 |
| cat__weather_clear |       0.45430 |
Impurity importance can favour many split opportunities; permutation measures validation performance loss and correlated features can share importance.

## XGBoost early stopping
Best iteration (zero-based): 99. Early stopping used only on fixed validation split; CV estimators do not use it.

## XGBoost CV results
| params_json                                                                                               |   cv_rmse_mean |   cv_rmse_std |   val_rmse |
|:----------------------------------------------------------------------------------------------------------|---------------:|--------------:|-----------:|
| {"model__subsample": 1.0, "model__n_estimators": 15, "model__max_depth": 2, "model__learning_rate": 0.07} |        9.72966 |       0.24055 |    9.58465 |
| {"model__subsample": 1.0, "model__n_estimators": 15, "model__max_depth": 4, "model__learning_rate": 0.12} |        6.57371 |       0.19004 |    6.47222 |
| {"model__subsample": 0.8, "model__n_estimators": 15, "model__max_depth": 4, "model__learning_rate": 0.12} |        6.56358 |       0.19223 |    6.44708 |
| {"model__subsample": 0.8, "model__n_estimators": 15, "model__max_depth": 4, "model__learning_rate": 0.03} |       10.92596 |       0.24948 |   10.78189 |
| {"model__subsample": 0.8, "model__n_estimators": 25, "model__max_depth": 3, "model__learning_rate": 0.12} |        6.00229 |       0.18648 |    5.89898 |
| {"model__subsample": 1.0, "model__n_estimators": 35, "model__max_depth": 2, "model__learning_rate": 0.03} |        9.77602 |       0.24195 |    9.62701 |
| {"model__subsample": 1.0, "model__n_estimators": 35, "model__max_depth": 4, "model__learning_rate": 0.03} |        8.27213 |       0.20166 |    8.18132 |
| {"model__subsample": 0.8, "model__n_estimators": 35, "model__max_depth": 4, "model__learning_rate": 0.12} |        5.15231 |       0.16099 |    5.10078 |
| {"model__subsample": 1.0, "model__n_estimators": 25, "model__max_depth": 2, "model__learning_rate": 0.03} |       10.62605 |       0.24910 |   10.46910 |
| {"model__subsample": 0.8, "model__n_estimators": 25, "model__max_depth": 4, "model__learning_rate": 0.07} |        6.67818 |       0.19677 |    6.58682 |
| {"model__subsample": 1.0, "model__n_estimators": 15, "model__max_depth": 4, "model__learning_rate": 0.03} |       10.92921 |       0.24813 |   10.78351 |
| {"model__subsample": 0.8, "model__n_estimators": 25, "model__max_depth": 3, "model__learning_rate": 0.03} |        9.87653 |       0.22968 |    9.76383 |
| {"model__subsample": 0.8, "model__n_estimators": 25, "model__max_depth": 3, "model__learning_rate": 0.07} |        7.37107 |       0.20835 |    7.24803 |
| {"model__subsample": 0.8, "model__n_estimators": 15, "model__max_depth": 3, "model__learning_rate": 0.03} |       11.28443 |       0.24505 |   11.13533 |
| {"model__subsample": 0.8, "model__n_estimators": 35, "model__max_depth": 4, "model__learning_rate": 0.07} |        5.88713 |       0.18484 |    5.80021 |
| {"model__subsample": 0.8, "model__n_estimators": 35, "model__max_depth": 2, "model__learning_rate": 0.03} |        9.75872 |       0.23925 |    9.61999 |
| {"model__subsample": 1.0, "model__n_estimators": 15, "model__max_depth": 2, "model__learning_rate": 0.12} |        8.26365 |       0.22863 |    8.12867 |
| {"model__subsample": 0.8, "model__n_estimators": 15, "model__max_depth": 3, "model__learning_rate": 0.07} |        8.84246 |       0.21682 |    8.71817 |
| {"model__subsample": 1.0, "model__n_estimators": 25, "model__max_depth": 3, "model__learning_rate": 0.12} |        6.01557 |       0.20223 |    5.87036 |
| {"model__subsample": 1.0, "model__n_estimators": 25, "model__max_depth": 4, "model__learning_rate": 0.07} |        6.69352 |       0.18906 |    6.58656 |

## Final residual analysis
Mean: -0.041979; sample SD: 4.920416.

| segment   |   n |    RMSE |   residual_std |
|:----------|----:|--------:|---------------:|
| Bengaluru | 518 | 4.62064 |        4.62496 |
| Delhi     | 450 | 4.74400 |        4.74727 |
| Hyderabad | 426 | 4.93114 |        4.93654 |
| Mumbai    | 525 | 4.82290 |        4.82748 |
| Pune      | 473 | 5.46644 |        5.46143 |

Distance bands: short <=3 km, medium >3 to 7 km, long >7 km.

| segment          |    n |     RMSE |   residual_std |
|:-----------------|-----:|---------:|---------------:|
| distance missing |   91 | 13.79562 |       13.84559 |
| long             |  330 |  5.58829 |        5.59295 |
| medium           | 1021 |  4.20033 |        4.19543 |
| short            |  950 |  3.59145 |        3.59334 |

Long-distance residual spread (5.59) is larger than short-distance spread (3.59); communicate uncertainty accordingly. Typical absolute error is 3.54 minutes. The least reliable distance segment is distance missing; synthetic data and assumed live features limit real-world generalisation.

## Artifact
SHA-256: `6f2a8757594244d19418ee8f73481df669e8e1031e89d7e277b559ce3bf195a4`; bytes: 3298. Reload prediction check passed. Never load untrusted joblib files.

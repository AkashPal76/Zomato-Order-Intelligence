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
| {"model__n_neighbors": 3}  |        7.70031 |       0.14352 |    7.72381 |
| {"model__n_neighbors": 5}  |        7.25082 |       0.20463 |    7.31549 |
| {"model__n_neighbors": 7}  |        7.07579 |       0.22619 |    7.09185 |
| {"model__n_neighbors": 9}  |        6.97450 |       0.21276 |    7.00147 |
| {"model__n_neighbors": 11} |        6.95658 |       0.23017 |    6.95306 |
| {"model__n_neighbors": 13} |        6.93828 |       0.21776 |    6.93094 |
| {"model__n_neighbors": 15} |        6.92667 |       0.21730 |    6.87239 |
| {"model__n_neighbors": 17} |        6.93498 |       0.22014 |    6.86103 |
| {"model__n_neighbors": 19} |        6.94426 |       0.22323 |    6.87729 |
| {"model__n_neighbors": 21} |        6.95686 |       0.23537 |    6.85298 |
| {"model__n_neighbors": 23} |        6.96596 |       0.23172 |    6.85949 |
| {"model__n_neighbors": 25} |        6.98461 |       0.23454 |    6.85598 |
| {"model__n_neighbors": 27} |        7.00892 |       0.23030 |    6.89206 |
| {"model__n_neighbors": 29} |        7.02302 |       0.22222 |    6.90999 |
| {"model__n_neighbors": 31} |        7.04648 |       0.22068 |    6.92271 |

## Ridge CV results
| params_json                             |   cv_rmse_mean |   cv_rmse_std |   val_rmse |
|:----------------------------------------|---------------:|--------------:|-----------:|
| {"model__alpha": 0.0001}                |        4.79339 |       0.14682 |    4.78715 |
| {"model__alpha": 0.0007196856730011522} |        4.79339 |       0.14682 |    4.78715 |
| {"model__alpha": 0.005179474679231213}  |        4.79339 |       0.14682 |    4.78715 |
| {"model__alpha": 0.03727593720314938}   |        4.79338 |       0.14683 |    4.78714 |
| {"model__alpha": 0.2682695795279725}    |        4.79338 |       0.14686 |    4.78704 |
| {"model__alpha": 1.9306977288832496}    |        4.79337 |       0.14710 |    4.78639 |
| {"model__alpha": 13.89495494373136}     |        4.79550 |       0.14881 |    4.78408 |
| {"model__alpha": 100.0}                 |        4.86459 |       0.15834 |    4.82988 |

## Lasso CV results
| params_json                             |   cv_rmse_mean |   cv_rmse_std |   val_rmse |
|:----------------------------------------|---------------:|--------------:|-----------:|
| {"model__alpha": 0.0001}                |        4.79333 |       0.14684 |    4.78703 |
| {"model__alpha": 0.0007196856730011522} |        4.79302 |       0.14700 |    4.78631 |
| {"model__alpha": 0.005179474679231213}  |        4.79176 |       0.14788 |    4.78207 |
| {"model__alpha": 0.03727593720314938}   |        4.79679 |       0.15123 |    4.77614 |
| {"model__alpha": 0.2682695795279725}    |        5.15315 |       0.17461 |    5.10188 |
| {"model__alpha": 1.9306977288832496}    |        6.93395 |       0.16297 |    6.96834 |
| {"model__alpha": 13.89495494373136}     |       14.55510 |       0.29125 |   14.30930 |
| {"model__alpha": 100.0}                 |       14.55510 |       0.29125 |   14.30930 |

## ElasticNet CV results
| params_json                             |   cv_rmse_mean |   cv_rmse_std |   val_rmse |
|:----------------------------------------|---------------:|--------------:|-----------:|
| {"model__alpha": 0.0001}                |        4.79334 |       0.14689 |    4.78693 |
| {"model__alpha": 0.0007196856730011522} |        4.79323 |       0.14731 |    4.78571 |
| {"model__alpha": 0.005179474679231213}  |        4.79751 |       0.15014 |    4.78271 |
| {"model__alpha": 0.03727593720314938}   |        4.92304 |       0.16383 |    4.87622 |
| {"model__alpha": 0.2682695795279725}    |        5.59059 |       0.17041 |    5.49452 |
| {"model__alpha": 1.9306977288832496}    |        8.75205 |       0.21105 |    8.60509 |
| {"model__alpha": 13.89495494373136}     |       14.12320 |       0.28517 |   13.89824 |
| {"model__alpha": 100.0}                 |       14.55510 |       0.29125 |   14.30930 |

## Regularisation interpretation
Lasso zero coefficients (4): num__hour_sin, num__hour_cos, cat__city_Mumbai, cat__cuisine_Pizza. L1 has a corner at zero, permitting exact zeros; L2 smoothly shrinks coefficients. A zero dummy indicates no fitted difference from its baseline.

## Forest diagnostics
OOB R2: 0.847188; validation R2: 0.845895.
| feature            |   impurity |
|:-------------------|-----------:|
| num__distance_km   |    0.71316 |
| num__prep_time_min |    0.14966 |
| num__distance_rain |    0.05836 |
| num__peak_hour     |    0.01942 |
| cat__weather_clear |    0.01794 |

| feature            |   permutation |
|:-------------------|--------------:|
| num__distance_km   |       9.99706 |
| num__prep_time_min |       3.30922 |
| num__distance_rain |       1.47449 |
| num__peak_hour     |       0.53468 |
| cat__weather_clear |       0.46700 |
Impurity importance can favour many split opportunities; permutation measures validation performance loss and correlated features can share importance.

## XGBoost early stopping
Best iteration (zero-based): 99. Early stopping used only on fixed validation split; CV estimators do not use it.

## XGBoost CV results
| params_json                                                                                               |   cv_rmse_mean |   cv_rmse_std |   val_rmse |
|:----------------------------------------------------------------------------------------------------------|---------------:|--------------:|-----------:|
| {"model__subsample": 1.0, "model__n_estimators": 15, "model__max_depth": 2, "model__learning_rate": 0.07} |        9.72966 |       0.24055 |    9.58465 |
| {"model__subsample": 1.0, "model__n_estimators": 15, "model__max_depth": 4, "model__learning_rate": 0.12} |        6.57371 |       0.19004 |    6.47222 |
| {"model__subsample": 0.8, "model__n_estimators": 15, "model__max_depth": 4, "model__learning_rate": 0.12} |        6.56328 |       0.19208 |    6.44708 |
| {"model__subsample": 0.8, "model__n_estimators": 15, "model__max_depth": 4, "model__learning_rate": 0.03} |       10.92596 |       0.24948 |   10.78189 |
| {"model__subsample": 0.8, "model__n_estimators": 25, "model__max_depth": 3, "model__learning_rate": 0.12} |        6.00229 |       0.18648 |    5.89898 |
| {"model__subsample": 1.0, "model__n_estimators": 35, "model__max_depth": 2, "model__learning_rate": 0.03} |        9.77602 |       0.24195 |    9.62701 |
| {"model__subsample": 1.0, "model__n_estimators": 35, "model__max_depth": 4, "model__learning_rate": 0.03} |        8.27196 |       0.20143 |    8.18132 |
| {"model__subsample": 0.8, "model__n_estimators": 35, "model__max_depth": 4, "model__learning_rate": 0.12} |        5.15930 |       0.16147 |    5.10092 |
| {"model__subsample": 1.0, "model__n_estimators": 25, "model__max_depth": 2, "model__learning_rate": 0.03} |       10.62605 |       0.24910 |   10.46910 |
| {"model__subsample": 0.8, "model__n_estimators": 25, "model__max_depth": 4, "model__learning_rate": 0.07} |        6.67804 |       0.19667 |    6.58682 |
| {"model__subsample": 1.0, "model__n_estimators": 15, "model__max_depth": 4, "model__learning_rate": 0.03} |       10.92921 |       0.24813 |   10.78351 |
| {"model__subsample": 0.8, "model__n_estimators": 25, "model__max_depth": 3, "model__learning_rate": 0.03} |        9.87653 |       0.22968 |    9.76383 |
| {"model__subsample": 0.8, "model__n_estimators": 25, "model__max_depth": 3, "model__learning_rate": 0.07} |        7.37107 |       0.20835 |    7.24803 |
| {"model__subsample": 0.8, "model__n_estimators": 15, "model__max_depth": 3, "model__learning_rate": 0.03} |       11.28443 |       0.24505 |   11.13533 |
| {"model__subsample": 0.8, "model__n_estimators": 35, "model__max_depth": 4, "model__learning_rate": 0.07} |        5.88653 |       0.18436 |    5.80053 |
| {"model__subsample": 0.8, "model__n_estimators": 35, "model__max_depth": 2, "model__learning_rate": 0.03} |        9.75872 |       0.23925 |    9.61999 |
| {"model__subsample": 1.0, "model__n_estimators": 15, "model__max_depth": 2, "model__learning_rate": 0.12} |        8.26365 |       0.22863 |    8.12867 |
| {"model__subsample": 0.8, "model__n_estimators": 15, "model__max_depth": 3, "model__learning_rate": 0.07} |        8.84246 |       0.21682 |    8.71817 |
| {"model__subsample": 1.0, "model__n_estimators": 25, "model__max_depth": 3, "model__learning_rate": 0.12} |        6.01557 |       0.20223 |    5.87036 |
| {"model__subsample": 1.0, "model__n_estimators": 25, "model__max_depth": 4, "model__learning_rate": 0.07} |        6.69431 |       0.19012 |    6.58656 |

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
SHA-256: `8a1e632b185c98d59376f49d635e5388ddbb1718f470f7007dd23bdff722f956`; bytes: 3492. Reload prediction check passed. Never load untrusted joblib files.

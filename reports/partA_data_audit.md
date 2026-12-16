# Part A — Data audit

## Cleaning log

| Step                         |   Rows |   Missing cells |
|:-----------------------------|-------:|----------------:|
| Raw                          |  12400 |            1245 |
| 1. Deduplicate               |  12000 |            1200 |
| 2. Standardise strings       |  12000 |            1440 |
| 3. Correct types             |  12000 |            1440 |
| 4. Remove impossible values  |  11960 |            1437 |
| 5. Flag outliers (both sets) |  11960 |            1437 |
| 6. Impute (both sets)        |  11960 |               0 |

All cleaning assertions passed. Split stratified by cancelled, seed 42. All subsequent fitted statistics and exploratory tests use training data only; test counts are descriptive checks.

| Split   |   Rows |   Flagged |   Cancellation rate |
|:--------|-------:|----------:|--------------------:|
| Train   |   9568 |       124 |           0.0654264 |
| Test    |   2392 |        30 |           0.0656355 |

Training IQR fences: -589.000, 2059.000. Extreme baskets retained.

| Imputed column   | Training fill value   |
|:-----------------|:----------------------|
| distance_km      | 3.56                  |
| prep_time_min    | 18.2                  |
| rider_load       | 2.0                   |
| weather          | clear                 |

## Joins and NumPy verification

Both joins have zero unmatched rows.

| city      | weather    |   mean_eta |   orders |   cancel_rate |
|:----------|:-----------|-----------:|---------:|--------------:|
| Bengaluru | clear      |    51.683  |     1332 |     0.0593093 |
| Bengaluru | heavy_rain |    65.6164 |      140 |     0.164286  |
| Bengaluru | rain       |    57.9879 |      420 |     0.052381  |
| Delhi     | clear      |    51.3877 |     1304 |     0.0521472 |
| Delhi     | heavy_rain |    64.7141 |      149 |     0.134228  |
| Delhi     | rain       |    57.2132 |      409 |     0.0464548 |
| Hyderabad | clear      |    51.418  |     1249 |     0.0568455 |
| Hyderabad | heavy_rain |    65.8387 |      119 |     0.117647  |
| Hyderabad | rain       |    56.6504 |      365 |     0.0630137 |
| Mumbai    | clear      |    51.4955 |     1502 |     0.0732357 |
| Mumbai    | heavy_rain |    64.6113 |      186 |     0.134409  |
| Mumbai    | rain       |    58.1499 |      431 |     0.0742459 |
| Pune      | clear      |    51.6214 |     1372 |     0.0510204 |
| Pune      | heavy_rain |    67.6938 |      162 |     0.160494  |
| Pune      | rain       |    57.2152 |      428 |     0.0560748 |

| city      |   Percent above 60 |
|:----------|-------------------:|
| Bengaluru |            30.2854 |
| Delhi     |            30.7197 |
| Hyderabad |            29.1979 |
| Mumbai    |            30.1085 |
| Pune      |            30.0204 |

| city      |   clear |   heavy_rain |    rain |
|:----------|--------:|-------------:|--------:|
| Bengaluru | 51.683  |      65.6164 | 57.9879 |
| Delhi     | 51.3877 |      64.7141 | 57.2132 |
| Hyderabad | 51.418  |      65.8387 | 56.6504 |
| Mumbai    | 51.4955 |      64.6113 | 58.1499 |
| Pune      | 51.6214 |      67.6938 | 57.2152 |

Maximum absolute difference: 1.06581410364e-13

## Exploratory statistics

| Column            |     Skew |   Log skew |
|:------------------|---------:|-----------:|
| delivery_time_min |  0.71726 | -0.0892038 |
| order_value_inr   | 10.5778  |  0.667194  |

| Feature       |   Pearson r |
|:--------------|------------:|
| distance_km   |    0.782005 |
| prep_time_min |    0.370282 |
| rider_load    |    0.19145  |

## Data quality (raw unique rows; overlapping defects counted once per dimension)

| Dimension    | Defect                        |   Affected rows | Step             |
|:-------------|:------------------------------|----------------:|:-----------------|
| Accuracy     | Impossible items/distance     |              40 | 4                |
| Completeness | Missing cells or NA weather   |            1382 | 2 and imputation |
| Consistency  | City, date or currency format |            4408 | 2–3              |
| Timeliness   | Outside stated window         |               0 | 3 and assertion  |

## Hypothesis tests (alpha = 0.05)

Both Shapiro samples contain 500 training rows. At least one fails the normality screen; use rank-based tests, which do not directly test means.

| Test           | H0                                   | H1                      |     Statistic |     p-value | Decision                                                 |
|:---------------|:-------------------------------------|:------------------------|--------------:|------------:|:---------------------------------------------------------|
| Shapiro clear  | Normal distribution                  | Not normal              |   0.965823    | 2.17467e-09 | Reject normality                                         |
| Shapiro rain   | Normal distribution                  | Not normal              |   0.982344    | 9.23174e-06 | Reject normality                                         |
| Mann–Whitney U | Equal distributions                  | Different distributions |   5.21652e+06 | 3.26992e-65 | Weather groups differ; consider weather in ETA planning. |
| Kruskal–Wallis | Equal city distributions             | At least one differs    |   2.99359     | 0.558898    | Insufficient evidence of city differences.               |
| Chi-square     | Payment and cancellation independent | Associated              | 182.225       | 2.91723e-39 | Payment mode is associated with cancellation.            |

Observed frequencies

| payment_mode   |    0 |   1 |
|:---------------|-----:|----:|
| card           | 1841 |  96 |
| cod            | 1574 | 247 |
| upi            | 4653 | 245 |
| wallet         |  874 |  38 |

Expected frequencies

| payment_mode   |        0 |        1 |
|:---------------|---------:|---------:|
| card           | 1810.27  | 126.731  |
| cod            | 1701.86  | 119.142  |
| upi            | 4577.54  | 320.459  |
| wallet         |  852.331 |  59.6689 |

Chi-square degrees of freedom: 3. Association does not establish causation; confounding may exist.

## 95% confidence interval

n=9568, mean=53.916607, sample SD=14.557477; interval [53.624911, 54.208304] minutes using the specified normal approximation.

In repeated sampling, approximately 95% of intervals constructed this way would contain the population mean.

Type I error: conclude clear and rain delivery times differ when the null is true. Type II error: fail to detect a real difference.

## Operational implications

Consider weather and distance when quoting an ETA. The city comparison alone does not justify a blanket surcharge or delay adjustment, and payment associations do not establish causation.

# Serving and responsible AI

## Service and release

GET / welcomes clients, /health checks liveness and /info lists models, versions and inputs. POST /predict/eta and /predict/cancel-risk use the fitted pipelines; /support/ask applies input, similarity and response checks. Missing indexes produce a refusal. See [verification](../docs/verification_log.md) for API parity, deliberate failure and measured latency.

The training gate checks binary labels, minority share, constant features, encoded widths and finite post-imputation values. A configurable 5% floor tolerates natural rarity while detecting sudden label loss. Release requires at least 30% ETA improvement, AP at least twice prevalence, valid probabilities, positive ETA and binary flags.

RMSE 4.9196 minutes, MAE 3.5356 minutes, R² 0.8887.

At threshold 0.59: average precision 0.34107, precision 0.2300, recall 0.6051, cost INR 5104.52 per 1,000 orders.

## Monitoring

Each worker counts requests and errors, keeps the last 100 successful risk flags and the last 10,000 middleware latencies. Confidence is the score for the selected class (not calibrated), top similarity for support, or null for errors and ETA without a fitted interval.

## Drift

All six numeric inputs are model features. KS ignores missing numeric values. PSI uses distinct reference decile edges with open tails and substitutes 0.0001 only for empty shares. A single promo bin cannot detect changes; check KS too. Weather uses clear, rain, heavy_rain and missing; KS is not applicable.

Reference missing weather: 193; test: 46. PSI below 0.1 means no drift, 0.1 through 0.2 means monitor, above 0.2 is significant.

### Original holdout

| feature         |   bins |         KS |        p |         PSI | status   |
|:----------------|-------:|-----------:|---------:|------------:|:---------|
| items           |      6 | 0.00804766 | 0.99962  | 0.000743792 | no drift |
| order_value_inr |     10 | 0.0132734  | 0.886114 | 0.00167648  | no drift |
| distance_km     |     10 | 0.0141768  | 0.847073 | 0.00308518  | no drift |
| prep_time_min   |     10 | 0.0143605  | 0.832381 | 0.00297127  | no drift |
| rider_load      |      5 | 0.00476866 | 1        | 0.000899002 | no drift |
| promo_used      |      1 | 0.00804766 | 0.99962  | 0           | no drift |
| weather         |      4 | —          | —        | 0.000681698 | no drift |

### Stress test: +4 km; heavy rain from 184 to 598 rows

Sample non-heavy rows including missing weather without replacement, seed 42.

| feature         |   bins |         KS |            p |         PSI | status            |
|:----------------|-------:|-----------:|-------------:|------------:|:------------------|
| items           |      6 | 0.00804766 | 0.99962      | 0.000743792 | no drift          |
| order_value_inr |     10 | 0.0132734  | 0.886114     | 0.00167648  | no drift          |
| distance_km     |     10 | 0.617845   | 3.40905e-321 | 4.89453     | significant drift |
| prep_time_min   |     10 | 0.0143605  | 0.832381     | 0.00297127  | no drift          |
| rider_load      |      5 | 0.00476866 | 1            | 0.000899002 | no drift          |
| promo_used      |      1 | 0.00804766 | 0.99962      | 0           | no drift          |
| weather         |      4 | —          | —            | 0.232559    | significant drift |

Investigate significant drift immediately or monitoring-level drift over two windows, checking first for broken instrumentation. Retrain on recent labelled data if degradation persists, and release only after the quality, model, output and fairness reviews pass.

## City fairness

| City      |   Orders |   Positives |   Selection |      TPR |      FPR |   Precision |
|:----------|---------:|------------:|------------:|---------:|---------:|------------:|
| Bengaluru |      518 |          33 |    0.177606 | 0.515152 | 0.154639 |    0.184783 |
| Delhi     |      450 |          25 |    0.153333 | 0.6      | 0.127059 |    0.217391 |
| Hyderabad |      426 |          29 |    0.173709 | 0.655172 | 0.138539 |    0.256757 |
| Mumbai    |      525 |          29 |    0.179048 | 0.655172 | 0.15121  |    0.202128 |
| Pune      |      473 |          41 |    0.17759  | 0.609756 | 0.136574 |    0.297619 |

Demographic parity gap 0.0257; equal opportunity gap 0.1400; selection ratio 0.8564 (not flagged against 0.80).

Selection is lowest in Delhi and highest in Mumbai. With only 25–41 positives per city, a few errors can move recall substantially. Review false positives with local teams and trial a second human check before calls. This limits unnecessary contact but increases workload and may delay useful interventions.

## Human oversight

The first cutoff minimises training out-of-fold cost. The call cutoff is the first higher sweep value reaching 35% out-of-fold precision, a proposed workload rule. Test volumes below use the original INR 120 missed-cancellation and INR 15 unnecessary-contact costs as a proxy for both channels; actual messaging and staffing costs require a pilot. A customer can decline contact without losing the order.

| Score          | Action               |   Orders |   Orders/1000 |   INR/1000 |
|:---------------|:---------------------|---------:|--------------:|-----------:|
| < 0.59         | No action            |     1979 |      827.341  |   3110.37  |
| 0.59 to < 0.78 | Confirmation message |      312 |      130.435  |   1630.43  |
| >= 0.78        | Human support call   |      101 |       42.2241 |    363.712 |

## Privacy

Treat synthetic fields as if deployed with real customers. Direct IDs identify records or accounts within the platform; combinations of quasi-identifiers can link activity. Free text may contain direct identifiers even when a sample does not.

| File | Direct identifiers or potentially identifying text | Quasi-identifiers | Non-identifying in isolation |
| --- | --- | --- | --- |
| orders.csv | order_id, customer_id, restaurant_id | order_ts, city, items, order_value_inr, distance_km, prep_time_min, rider_load, payment_mode, delivery_time_min | weather, promo_used, cancelled, refund_issued |
| restaurants.csv | restaurant_id | cuisine, rating, avg_prep_min, price_tier | — |
| customers.csv | customer_id | city, monthly_orders, avg_order_value_inr, promo_share, late_night_share | — |
| interactions.csv | user_id, restaurant_id | rating | — |
| tickets.csv | ticket_id, text | — | category |
| anomaly_truth.csv | order_id | — | — |
| help_center.json | — | — | doc_id, text (public policy) |
| golden_set.json | — | — | question (authored test), expected_doc_id |
| Cleaned and imputed splits | Same as orders | Same as orders | Same as orders plus is_value_outlier |

Pseudonymisation substitutes a token that can still be linked using additional information. Anonymisation removes identifying information so reasonable re-identification is no longer possible. Log no identifiers, even pseudonyms: latency and flag rates require no longitudinal tracking. Restrict log access and retention because timestamps and unusual scores could still be linked to other records.

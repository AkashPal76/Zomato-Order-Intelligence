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

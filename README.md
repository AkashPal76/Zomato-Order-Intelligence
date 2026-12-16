# Zomato Order Intelligence

How long will an order take, and when is it worth calling the customer to confirm it? This project explores both questions using synthetic orders. The data and policies are fictional.

## What the models found

### Delivery time

Lasso had the lowest cross-validation RMSE. On held-out orders, its estimates were off by **3.54 minutes on average** in absolute terms. RMSE was 4.92 minutes, compared with 14.75 minutes for a prediction that always used the training mean.

The model assumes the kitchen can estimate prep time and that rider load is available at checkout. The full comparison is in `experiments/experiment_log.csv`.

### Cancellation risk

A missed cancellation costs ₹120 in this exercise, while an unnecessary call costs ₹15. That difference matters when deciding which orders to flag. The lowest cost on out-of-fold training predictions came at an XGBoost score of **0.59**. This score isn't a calibrated probability.

### Did the neural network help?

The PyTorch network used the same preprocessing and test orders as XGBoost. At their respective cost-based thresholds, the network cost ₹6,058 per 1,000 orders versus ₹5,105 for XGBoost. XGBoost also caught more cancellations, so it remains the model used by the API.

### Customers and recommendations

K-means identified three customer groups. A simple z-score rule detected the injected abnormal baskets with an F1 of 1.000. Those baskets were deliberately extreme, so this result says little about subtler anomalies.

On the separate restaurant rating panel, item-based recommendations beat the global mean: **1.005450 vs 1.175105 RMSE**. Panel user IDs are unrelated to order customer IDs.

## Reproduce Parts A–C

Use Python 3.11 or 3.12 in a virtual environment. Start in the repository root so the feature pipeline can find the restaurant lookup.

```bash
python -m pip install -r requirements.txt
python data/generate_data.py
python -m scripts.partA_clean_and_audit
python -m scripts.partB_eta
python -m scripts.partB_cancel
python -m scripts.partB_neural
python -m scripts.partC_customer_intelligence
```

Cleaning leaves 11,960 of the original 12,400 rows. The models use the split **before imputation** so each training fold learns its own fill values. The neural network needs the fitted cancellation pipeline, which is why it comes last in Part B.

Results are in `reports/` and fitted models are in `models/`. Only load model files from trusted sources.

## Start the API

```bash
python -m uvicorn app.main:app --port 8000
```

Check `GET /health` before posting an order to `/predict/eta` or `/predict/cancel-risk`. The support endpoint currently uses the TF-IDF fallback.

## Data dictionary

| **File**                               | **Columns and meaning**                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| -------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `orders.csv` (raw, deliberately dirty) | `order_id` identifier; `customer_id` joins to `customers.csv`; `restaurant_id` joins to `restaurants.csv`; `order_ts` order time, stored as text in **two formats** (`YYYY-MM-DD HH:MM` and `DD/MM/YYYY HH:MM`); `city` with inconsistent case, stray spaces and the spelling "Bangalore"; `items` number of items; `order_value_inr` basket value in Indian Rupees, some rows stored as text such as `INR 1,240`; `distance_km` restaurant-to-customer distance; `prep_time_min` kitchen preparation time; `rider_load` orders already assigned to the rider; `weather` (`clear`, `rain`, `heavy_rain`, or the text `NA`); `payment_mode`; `promo_used` (0/1); `delivery_time_min` **target of Part B, Stage 1 (ETA)**; `cancelled` (0/1) **target of Part B, Stage 2 (cancellation risk)**; `refund_issued` (0/1) recorded after the order outcome. |
| `restaurants.csv`                      | `restaurant_id`, `cuisine`, `rating`, `avg_prep_min`, `price_tier` (1 to 3).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| `customers.csv`                        | `customer_id`, `city`, `monthly_orders`, `avg_order_value_inr`, `promo_share`, `late_night_share` (three hidden behavioural segments; used in Part C).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| `interactions.csv`                     | `user_id`, `restaurant_id`, `rating` (1 to 5). A separate rating panel: `user_id` is **not** the `customer_id` of `customers.csv`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| `tickets.csv`                          | `ticket_id`, `text`, `category` (`delivery_delay`, `refund`, `wrong_item`, `payment_failure`, `food_quality`, `account`).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| `help_center.json`, `golden_set.json`  | 18 policy documents (`doc_id`, `text`) and 16 questions with the `expected_doc_id` that answers each.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| `anomaly_truth.csv`                    | `order_id` of the 120 orders into which an abnormal basket (25 to 39 items, INR 14,000 to 40,000) was injected. Use it only to score anomaly detectors in Part C.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |

The four split files contain cleaned orders plus `is_value_outlier`; only the imputed variants fill missing values.





## Part D — AI Support Assistant

Features:

- Zero-shot and few-shot ticket triage
- ChromaDB vector storage
- TF-IDF and BM25 retrieval
- Hybrid Reciprocal Rank Fusion
- Similarity-based refusal guardrail
- Prompt injection detection
- Personal information masking
- Automated and independent human evaluation

### Execution

```bash
python -m scripts.partD_build_index
python -m scripts.partD_evaluate
```

### Evaluation Results

| Metric | Result |
|---|---:|
| Ticket triage accuracy (stub) | 100% |
| Retrieval Hit Rate@3 | 75% |
| MRR | 0.6224 |
| Similarity threshold | 0.30 |
| Combined correct behaviour | 58.33% |
| Human-judge mean absolute difference | 1.25 |
| Within-one-point agreement | 62.50% |

ChromaDB integration was successfully verified on Windows. Assignment-permitted deterministic fallbacks were used for unavailable neural models.
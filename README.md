# Zomato Order Intelligence

How long will delivery take? Which orders warrant a confirmation call? What can support promise when something goes wrong? This project studies those decisions with synthetic orders, customer profiles, ratings and policy documents. It uses no real Zomato data or policies.

| Part | Question | Main finding |
| --- | --- | --- |
| [A · Data audit](#part-a--data-audit) | Which orders can we trust? | 11,960 orders remain after removing duplicates and impossible records. |
| [B · Predictive models](#part-b--predictive-models) | Which estimates and risk scores are useful at checkout? | Lasso reduced ETA RMSE by 66.65%. Logistic regression, statistically tied with XGBoost, caught more cancellations at lower cost than the neural network. |
| [C · Customer intelligence](#part-c--customer-intelligence) | Who orders, what looks unusual, and which restaurants might people like? | Three behavioural groups emerged. Item-based recommendations beat the global rating baseline. |
| [D · Support assistant](#part-d--support-assistant) | Can support find a relevant policy and recognise when to decline? | After re-ranking, the correct policy ranked first for 13 of 16 questions; all 8 unrelated questions were refused. |
| [E · Serving and oversight](#part-e--serving-and-oversight) | Can we reproduce predictions and detect changes? | Five orders matched offline predictions within 1e-9. Distance drift triggered an alert. |

## Reproducing the results

Start in the repository root with a Python 3.12 virtual environment activated. The module commands below work in PowerShell and Bash without setting `PYTHONPATH`. Relative paths matter: even a saved prediction pipeline reads the restaurant lookup from disk.

For a fresh Windows CPU setup, start here instead of activating an older environment. The pinned stack uses ChromaDB 1.5.9, FastAPI 0.168.1 and PyTorch 2.15.0 (see the [dependency audit](docs/decisions.md#dependency-security-review-16-december-2026)). The CPU wheel index below is a package source, not a separate deliverable.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu "torch==2.15.0+cpu" -r requirements.txt
python -m pip check
```

The generator uses seed **2026**. The analysis scripts use **42** for random splits, sampling and stochastic model fits. Rebuilding the project overwrites generated data, reports and fitted models. To inspect the submitted results without changing them, follow the report links in each section.

| Command, in execution order | Expected result from the recorded run |
| --- | --- |
| `python data/generate_data.py` | 12,400 raw rows, 400 duplicates, 19,694 ratings and 600 tickets |
| `python -m scripts.partA_clean_and_audit` | 9,568 training and 2,392 test orders; no missing cells after imputation |
| `python -m scripts.partB_eta` | Lasso selected; test RMSE 4.9196 minutes |
| `python -m scripts.partB_cancel` | Logistic regression selected; confirmation threshold 0.10 |
| `python -m scripts.deployment_validation` | Supplementary chronological check; writes [reports/deployment_validation.md](reports/deployment_validation.md) |
| `python -m scripts.partB_neural` | 4,353 parameters; best epoch 8; stopped at epoch 16 |
| `python -m scripts.partC_customer_intelligence` | Three segments; item-based RMSE 1.005450 |
| `python -m scripts.partD_build_index` | 18 policies, 384 dimensions, cosine space; refund-only query returns RF-02, RF-03, RF-01 |
| `python -m scripts.partD_evaluate` | About 50 minutes on a CPU: cross-encoder Hit@3 0.875, MRR 0.862; threshold 0.25 |

Run each stage only once. Part D downloads about 3.2 GB of local models on first use; see the [setup notes](docs/partD_install.md).

## Part A — Data audit

[Cleaning functions](src/cleaning.py) · [Audit script](scripts/partA_clean_and_audit.py) · [Full audit](reports/partA_data_audit.md)

### How 12,400 rows became 11,960 orders

The raw import treats blank cells as missing but preserves the literal weather code `NA`. This lets the audit distinguish missing information already present at import from missing information revealed by cleaning. The last column counts **cells**, not orders, across distance, preparation time, rider load and weather.

| Step | Rows | Missing cells |
| --- | ---: | ---: |
| Raw import | 12,400 | 1,245 |
| Keep the first copy of each duplicate | 12,000 | 1,200 |
| Standardise city names and convert weather `NA` to missing | 12,000 | 1,440 |
| Parse timestamps and convert rupee amounts to numbers | 12,000 | 1,440 |
| Exclude zero-item orders and negative distances | 11,960 | 1,437 |
| Flag extreme values without dropping orders | 11,960 | 1,437 |
| Fill missing values in separate copies | 11,960 | 0 |

The increase of 240 missing cells is intentional. City cleanup trims spaces, normalises case and maps Bangalore to Bengaluru. Currency cleanup removes the INR prefix and commas. Dates use separate year-first and day-first formats so that, for example, `04/03/2026` means 4 March, not 3 April.

Assertions check for duplicates, exactly five cities, positive item counts and observed distances, numeric basket values, and timestamps from 1 January through 30 April 2026. The audit removes 25 zero-item rows and 15 negative-distance rows. A very expensive but otherwise valid basket stays in the data for Part C.

### Why there are four split files

The 80/20 split is stratified by cancellation **before** computing fences, fill values or exploratory statistics. The training cancellation rate is 6.54%, compared with 6.56% on test.

| Files in `data/` | Use |
| --- | --- |
| `train.csv`, `test.csv` | Preserve missing inputs. Part B fits imputation inside each training fold. Part C combines these files only for basket detection. |
| `train_imputed.csv`, `test_imputed.csv` | Apply the training medians and mode. The imputed training data drives the statistical audit. |

The training IQR fences were −₹589 and ₹2,059. The resulting `is_value_outlier` flag marked 124 training and 30 test orders. The fill values were 3.56 km, 18.2 preparation minutes, two assigned orders and clear weather. Neither the fences nor the fills use test statistics.

### What the audit found

Both left joins matched every training order to a restaurant and customer. Separate merge indicators check each join; the order's city is retained. Pandas grouped the results by city and weather. Independent NumPy masks reproduced the 5 × 3 mean-time matrix and each city's share of deliveries over 60 minutes, with a maximum discrepancy of 1.07 × 10⁻¹³.

Distance had the strongest linear association with delivery time (Pearson r = 0.782), followed by preparation time (0.370) and rider load (0.191). Logging basket value reduced skewness from 10.578 to 0.667. Delivery-time skewness fell from 0.717 to −0.089. These transformations describe the distributions; they do not replace the original baskets.

| Question, α = 0.05 | Evidence | Interpretation |
| --- | --- | --- |
| Are delivery times normally distributed? | Shapiro–Wilk on 500 orders per group: clear p = 2.17 × 10⁻⁹, rain p = 9.23 × 10⁻⁶ | Both groups failed the normality check, so the comparisons below use ranks. |
| Do clear and rainy conditions differ? | Mann–Whitney U ≈ 5.22 million, p = 3.27 × 10⁻⁶⁵ | The distributions differ. Weather is worth including in ETA estimates; this test does not directly compare means. |
| Do the five cities differ? | Kruskal–Wallis H = 2.994, p = 0.559 | The sample does not support a blanket city adjustment. It does not prove that cities are identical. |
| Is payment mode independent of cancellation? | χ² = 182.225, 3 degrees of freedom, p = 2.92 × 10⁻³⁹ | The variables are associated. Other differences between orders could explain the association. |

Mean delivery time was **53.92 minutes**. The 95% interval for the population mean was **53.62–54.21 minutes**, using the sample mean ± 1.96 × SD/√n. Repeating this procedure would capture the population mean about 95% of the time. This is not a delivery window for an individual order.

For the weather comparison, a false positive means reporting a difference that does not exist. A false negative means overlooking a real difference.

## Part B — Predictive models

All three stages use the same 2,392 held-out orders. Selection, tuning and stopping decisions use training data. The test results below compare choices already made.

### Shared checkout features

[Feature pipeline](src/features.py) · [Experiment log](experiments/experiment_log.csv)

Both saved pipelines start with a `FunctionTransformer` that calls `build_features`. It joins restaurant metadata, extracts hour and a 19:00–21:59 peak indicator, encodes hour with sine and cosine, creates a distance × wet-weather interaction and assigns a distance band.

Restaurant frequency is the number of training orders for that restaurant. The dictionary is computed once from the full training inputs without labels and stored in the transformer. An unseen restaurant gets a frequency of zero. A single API request therefore cannot change the count.

| Input | Treatment and reason |
| --- | --- |
| Order ID and customer ID | Excluded to avoid learning individual identifiers. |
| Restaurant ID and timestamp | Used to construct features, not passed through as raw identifiers or strings. |
| Actual delivery time, cancellation and refund status | Outcomes, not checkout inputs. Each supervised model receives its own target separately. |
| Preparation time and rider load | Kept as a kitchen estimate and dispatch snapshot. If only final measurements exist, these models need retraining. |
| Outlier flag | Excluded; the original basket value and item count remain available. |

Numeric features use median imputation and standardisation. Categorical features use the mode and one-hot encoding with unknown categories ignored. Linear models drop one level per category so the intercept and dummy columns are identifiable. The design including the intercept had rank **32 out of 32**.

### Stage 1: estimating delivery time

[Training script](scripts/partB_eta.py) · [ETA report](reports/partB_eta_model.md)

The baseline gives every customer the training mean. The success target was a 30% reduction in test root mean squared error (RMSE). RMSE gives more weight to large misses; mean absolute error (MAE) is easier to translate into the typical number of minutes missed.

Five shuffled training folds compared linear regression, scaled nearest neighbours, Ridge, Lasso, ElasticNet, random forest and XGBoost. The search covered odd neighbour counts from 3 to 31, eight logarithmically spaced penalties per regularised model and 20 sampled XGBoost configurations. A fixed 80/20 split within training supplied validation scores and the XGBoost early-stopping check. Early stopping was not used inside cross-validation.

The experiment log records the SHA-256 of the training CSV, parameters, fold scores and validation RMSE. Only the `FINAL` row contains test metrics. The selected Lasso was refitted on all 9,568 training orders.

| Test metric | Result |
| --- | ---: |
| Training-mean baseline RMSE | 14.750 min |
| Lasso RMSE | 4.920 min |
| Relative improvement | 66.65% |
| Lasso MAE | 3.536 min |
| R² | 0.889 |

In the unregularised linear model, heavy rain added about 14.08 minutes relative to clear weather and ordinary rain added 6.01, holding the other columns fixed. A one-standard-deviation increase in distance corresponded to 10.99 minutes, **not** 10.99 minutes per kilometre. Lasso's L1 penalty set four coefficients to zero: both cyclic hour terms and the Mumbai and Pizza indicators. Ridge's squared penalty generally shrinks coefficients without setting them exactly to zero.

The forest's out-of-bag and validation R² were close (0.847 and 0.846). Both impurity and permutation importance ranked distance first. The former measures improvements at tree splits; the latter measures the validation error increase when a feature is shuffled. Correlated predictors can substitute for each other, so other ranks need not agree. XGBoost's best validation iteration was 99, the last round tested.

**Where ETA is least reliable.** The average residual (actual minus predicted) was −0.042 minutes, but this near-zero average hides sizeable errors.

| Distance | Test orders | RMSE, minutes |
| --- | ---: | ---: |
| Up to 3 km | 950 | 3.59 |
| Over 3 through 7 km | 1,021 | 4.20 |
| Over 7 km | 330 | 5.59 |
| Missing | 91 | 13.80 |

A wider delivery window makes sense for longer trips. If distance is missing, asking for a location check is more useful than displaying an exact minute. The [ETA report](reports/partB_eta_model.md) also breaks errors down by city and records the saved pipeline's size and checksum.

### Stage 2: deciding when to confirm an order

[Training script](scripts/partB_cancel.py) · [Risk report](reports/partB_cancel_risk.md) · [Cost sweep](reports/cancel_cost_sweep.csv)

Only 626 training orders and 157 test orders were cancelled. Predicting completion every time would reach **93.44% accuracy** without finding a single cancellation. Average precision (AP, used here for PR-AUC) measures how well the ranking concentrates cancellations near the top. The no-skill test reference is 0.0656.

A deliberately invalid logistic model reached ROC-AUC 0.9980 by including refund status and actual delivery time. That result demonstrates leakage: neither outcome is known when the team must act.

The same five stratified folds compared ordinary logistic regression, class-weighted logistic regression, SMOTE logistic regression, a weighted forest and XGBoost with class weighting. SMOTE generated synthetic examples only inside each training fold. Ordinary logistic regression led XGBoost by **0.262701 vs 0.260418** mean AP. The gap was far smaller than logistic regression's fold standard deviation of 0.0345, so the selection rule picked a winner without establishing a clear advantage. Restaurant frequency is learned inside each fold's training rows; when it was computed once on all training rows, XGBoost led by 0.0003 instead, which shows how fragile this ranking is.

The script checks precision, recall and F1 against confusion-matrix arithmetic. A separate decision-tree experiment verifies root Gini impurity and shows that pruning reduced the training–test AP gap from 0.9247 to 0.0034.

**Why 0.10 instead of 0.50?** The team pays ₹120 for a missed cancellation and ₹15 for an unnecessary confirmation. The script scores thresholds from 0.05 through 0.95 in steps of 0.01 using out-of-fold training predictions. Cost per 1,000 orders is `1000 × (120 × FN + 15 × FP) / n`.

| Test threshold | Unnecessary calls | Missed cancellations | Precision | Recall | Cost per 1,000 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.50 | 6 | 144 | 68.42% | 8.28% | ₹7,261.71 |
| 0.10 | 340 | 63 | 21.66% | 59.87% | ₹5,292.64 |

On these orders, the lower threshold added 334 confirmation messages but caught 81 more cancellations, cutting the cost by ₹1,969.07 per 1,000 orders. The savings depend on the assumed costs. Unweighted logistic regression gives roughly calibrated scores, so the chosen 0.10 sits close to the decision-theory rule 15 / (15 + 120) = 0.111; the [deployment validation](reports/deployment_validation.md) measures calibration directly. A flag calls for confirmation, not automatic cancellation.

Tree SHAP explains the runner-up XGBoost model's **raw log-odds**, not probability; the selected logistic model is explained by its coefficients. The report ranks features by mean absolute contribution and checks that the base value plus all contributions reproduces the raw margin within 0.0001 for high-, median- and low-risk examples.

### Stage 3: did the neural network help?

[PyTorch training](scripts/partB_neural.py) · [Challenger report](reports/partB_neural_challenger.md)

The network takes the 31 features produced by the fitted Stage 2 preprocessor of the selected logistic pipeline, converted to dense arrays. Hidden layers of 64 and 32 units each apply batch normalisation before ReLU. A single linear output produces a logit. The linear layers use He initialisation. Counting weights, biases and batch-normalisation parameters gives **4,353**, matching PyTorch.

Training used 7,654 orders, with 1,914 reserved for stratified validation. Each shuffled batch of 256 clears gradients, computes logits and weighted binary cross-entropy, backpropagates, then takes an Adam step. Evaluation disables gradients. The learning rate halves on a validation AP plateau. With patience eight and a 60-epoch cap, training stopped at epoch 16 and restored epoch 8. Reloaded validation logits matched within 10⁻⁶.

As the brief requires, the Stage 2 preprocessor is reused without refitting, so the validation rows were part of its fit and validation is not fully independent of that step. The test orders were never used to fit preprocessing or pick thresholds.

| Model | Threshold source | Test AP | Recall | Precision | Cost per 1,000 |
| --- | --- | ---: | ---: | ---: | ---: |
| Logistic regression | Out-of-fold, 0.10 | 0.3360 | 59.87% | 21.66% | ₹5,292.64 |
| Neural network | Validation, 0.62 | 0.2841 | 55.41% | 21.64% | ₹5,487.04 |
| XGBoost (Stage 2 runner-up, reference) | Out-of-fold, 0.58 | 0.3411 | 61.78% | 22.77% | ₹5,073.16 |

The network matched logistic regression's precision but missed more cancellations, costing about ₹194 more per 1,000 orders, and it has no comparable explanation; logistic regression is the recommended model for confirmation decisions. The XGBoost row answers the brief's comparison with the tree model: its threshold was also fixed out of fold before any test prediction, and on these test orders it cost ₹219 less than logistic regression. Cross-validation, not the test set, chose between them, and they were tied there; switching to XGBoost because of this test result would be test-set selection, so it is reported but not acted on.

### Deployment-style check (supplementary)

[Script](scripts/deployment_validation.py) · [Report](reports/deployment_validation.md)

The graded models keep the brief's random stratified split. As a check on how they would behave on genuinely later orders, the script sorts all 11,960 cleaned orders by `order_ts`: the first 60 percent fit, the next 20 percent choose the model, the calibration method (none, Platt or isotonic, fitted by cross-validation inside the fit period) and the cost threshold, and the last 20 percent are scored once. Lasso's ETA RMSE was 4.69 minutes on the last period. Cancellation AP was 0.244, close to the cross-validated 0.26, so the random test split's 0.336 was favourable. The validation period picked Platt-calibrated XGBoost at 0.11; it cost ₹5,788.04 per 1,000 later orders, exactly the same as the graded rule (uncalibrated logistic regression at 0.10). Calibration made XGBoost's probabilities usable (expected calibration error 0.305 before, 0.014 after) but did not lower the cost.

`python -m unittest tests.test_leakage` fails if an outcome column (`delivery_time_min`, `cancelled`, `refund_issued`) or an identifier enters the feature list, if feature construction or a saved pipeline's predictions change when outcomes are scrambled, if restaurant frequency is learned from rows outside the fit, or if any model input lacks a declared availability time in the [feature schema](src/feature_schema.py).

**Saved outputs:** `models/eta_pipeline.joblib`, `models/cancel_pipeline.joblib`, `models/cancel_threshold.json`, `models/cancel_mlp.pt` and `models/cancel_mlp_threshold.json`. The neural checkpoint contains weights, not the preprocessing pipeline. Load model files only from trusted sources.

## Part C — Customer intelligence

[Analysis script](scripts/partC_customer_intelligence.py) · [Profiles, detector scores and recommendations](reports/partC_customer_intelligence.md)

Part C uses three separate populations. Segmentation describes the 1,800 customer profiles. Basket detection examines all cleaned orders. The recommender uses an independent panel of restaurant ratings. A panel user cannot be matched to an order customer by ID.

### Which customers behave similarly?

Monthly order count, average basket value, promo share and late-night share are standardised so rupee amounts do not dominate Euclidean distances. K-means uses ten initialisations for each K from 2 to 7.

Within-cluster sum of squares (WCSS) measures how tightly points gather around their centres. The Dunn index divides the smallest distance between points in different clusters by the largest within-cluster distance. Lower WCSS and higher Dunn are preferable, but WCSS also tends to fall simply because more centres are available.

| K | WCSS | Dunn |
| ---: | ---: | ---: |
| 2 | 3,587.04 | 0.1740 |
| 3 | 900.64 | 0.3342 |
| 4 | 811.79 | 0.0108 |
| 5 | 741.75 | 0.0138 |
| 6 | 702.15 | 0.0282 |
| 7 | 667.21 | 0.0282 |

Moving from two to three clusters cut WCSS by 74.9%. A fourth cut it by only 9.9% and sharply reduced separation. Both measures support **three segments**. The averages below use the original units.

| Segment | Customers | Orders/month | Basket | Promo share | Late-night share | Action to test |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Premium late-night | 338 | 5.08 | ₹647.27 | 15.0% | 40.2% | Offer premium bundles from restaurants open late. |
| Occasional budget | 842 | 3.06 | ₹280.62 | 10.1% | 5.4% | Test a low minimum spend for a return-order offer. |
| Frequent promo | 620 | 9.01 | ₹421.31 | 45.1% | 9.7% | Compare loyalty coupons with a no-coupon group. |

Principal component analysis (PCA) explains 53.41%, 40.46%, 3.37% and 2.76% of variance across the four components. Two components retain 93.87%, so reaching 95% requires three. The report gives two-dimensional centroid coordinates for comparison. Clustering uses all four features because a linear projection can hide nonlinear patterns and distort distances.

### Which baskets need review?

For this unsupervised comparison only, the two cleaned splits are combined and missing numeric inputs filled with medians. The 120 injected order IDs are used for scoring, never as detector inputs. The value rules use basket value alone. Isolation Forest also sees item count, distance, preparation time and rider load.

| Detector | Flagged | True positives | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Absolute z-score above 3 | 120 | 120 | 1.000 | 1.000 | 1.000 |
| Outside 1.5 × IQR fences | 156 | 120 | 0.769 | 1.000 | 0.870 |
| Isolation Forest, 1% contamination | 120 | 117 | 0.975 | 0.975 | 0.975 |

The IQR count differs from Part A because these fences use the combined population. For Isolation Forest, reducing contamination to 0.5% caught only 60 anomalies. Raising it to 2% caught all 120 but flagged another 120 ordinary orders.

The z-score rule is the simplest starting point for **manual review** here. The injected baskets were unusually large in both quantity and price. With more frequent extremes, the mean and standard deviation can rise enough to mask unusual values. Part A's skewness of 10.58 is a warning against treating perfect detection here as evidence of real-world fraud detection.

### Which restaurants should appear next?

The panel contains 19,694 ratings from 2,996 active users across 80 restaurants. About 91.78% of the active-user matrix is empty. The random holdout contains 3,939 ratings; only the other 15,755 contribute to the evaluation fit.

1. Subtract each user's training mean from their observed ratings. Fill unrated entries with zero **after** centring.
2. Compute cosine similarity between restaurant columns. For a candidate, keep up to ten positively similar restaurants the user rated, breaking similarity ties by smaller restaurant ID.
3. Add the similarity-weighted average of centred ratings to the user's mean. Divide by the sum of absolute similarities. With no positive neighbour, use the user's mean; with no training history, use the global training mean.

Held-out RMSE fell from **1.175105** for the global mean to **1.005450** for item-based filtering. Shared tastes helped even with sparse overlap, though a user with few ratings may get many tied predictions.

For the final lists, the recommender refits on all ratings and excludes every restaurant already rated. It sorts by predicted rating rounded to six decimals, then by smaller ID.

| Panel user | Restaurant IDs in recommendation order | Top predicted rating |
| ---: | --- | ---: |
| 1 | 71, 58, 56, 46, 6 | 2.469076 |
| 2 | 42, 68, 10, 8, 59 | 4.781524 |
| 3 | 1, 11, 12, 13, 14 | 4.000000 |

All five predictions for user 3 equal 4.0. The ID tie-break determines their order, so the first recommendation is not a stronger preference than the fifth.

## Part D — Support assistant

### Current API and security checks (18 December 2026)

Serving now quotes one policy verbatim or refuses. Qwen remains an offline experiment, not a request-time dependency. Normalized rules and MiniLM intent similarity screen questions. Only sanitized questions reach retrieval. For ordinary queries the top dense and selected rankings must agree, cosine must reach at least 0.40, and the top ranking margin must reach 0.01. Explicit policy IDs must match the selected source and meet the configured evidence threshold. Quotes that change under redaction are withheld. Redaction covers common email/UPI, PAN, numeric ID, phone, card and labelled secret formats, not arbitrary names, addresses or all sensitive data.

Run `python -m unittest tests.test_privacy` and `python -m tests.api_checks`, then `python -m scripts.support_benchmark` with cached models and the index. The [benchmark](scripts/support_benchmark.py) compares exact quotes and IDs against the local corpus and expected labels without an LLM judge. On the 16 tuning questions: **10 correct, 6 refused, 0 wrong**; all 8 out-of-scope questions refused. Original guard cases: 10/10 blocked, 10/10 benign allowed. [Additional regression set](tests/support_holdout.json): 6/6 blocked and 6/6 benign allowed. A further frozen set of [36 policy paraphrases and 10 unrelated questions](tests/support_extended_eval.json), two per policy, gave **33 correct, 3 refused, 0 wrong** and 10/10 refused. Its labels were written by the author, not graded by an independent person, and `tests.test_leakage` fails if any of its questions appears in the tuning data. These small sets are not independent human validation. For blind human validation, a person who has not seen the tuning questions writes `data/human_blind_eval.json` as a list of `{"question": ..., "expected_doc_id": "ZPOL-…" or null}` rows (null means the assistant should refuse), labelling each from `data/help_center.json` before any run; the benchmark then scores it, and `tests.test_leakage` rejects any overlap with tuning data. No such set exists yet. Pass a separate reviewer-labelled JSON file as the first benchmark argument (pairs of action and question, same format); freeze rules before collecting it and retire used examples to regression tests. Historical human grades do not apply to new answers.

Support limits per process: 16 KiB JSON, 2,000 characters, 30 admitted calls per minute, one concurrent inference (429 when busy), 20-second response timeout (504). Timed-out work retains its slot until completion. Monitor status and latency in the prediction log; enforce host memory limits and shared quotas separately for multi-worker deployments.

### Original Part D experiment (historical, before serving hardening)

[Support logic](app/support.py) · [Language-model helpers](app/language.py) · [Index builder](scripts/partD_build_index.py) · [Evaluation script](scripts/partD_evaluate.py) · [Full results](reports/partD_support_assistant.md) · [Setup notes](docs/partD_install.md)

Ticket routing and policy answering are separate tasks. A ticket such as “refund not received yet” needs a queue; a question about how long a refund takes needs the right policy and its conditions. A correct queue does not guarantee a correct answer.

**Free-path choices.** Every model runs locally on the CPU, with no API key: `Qwen/Qwen2.5-1.5B-Instruct` for triage, answers, the judge and the level-2 injection check (greedy decoding); `sentence-transformers/all-MiniLM-L6-v2` for dense retrieval; `cross-encoder/ms-marco-MiniLM-L-6-v2` for re-ranking; ChromaDB in-process with local persistence. Qwen2.5-0.5B was tried first, but it contradicted the policy it was given (it allowed cash on delivery for a 4,500-rupee order) and missed most injection attempts, so the 1.5B model is used. Deterministic stubs remain only as fallbacks when the weights are unavailable (for example in the container); no reported number comes from a stub except one judge row the report marks.

### Ticket routing

The [zero-shot](prompts/triage_zero_shot.txt) and [few-shot](prompts/triage_few_shot.txt) prompts each give a role, the task, the six labels with one-line definitions, the one-label constraint and the JSON output format `{"category": "<label>"}`. `classify_ticket` validates the label and counts anything else as an invalid output. On the 100 tickets from `tickets.sample(100, random_state=42)` both prompts scored **100%** with no invalid outputs, so the six examples (asserted text-disjoint from the sample) changed nothing measurable. The label definitions already use the vocabulary of the generator's 30 base complaints, which makes this sample easy; it says little about real, more varied tickets.

### Searching the help centre

Each policy is indexed as `<doc_id>: <text>`, so a customer can search by policy code. The longest policy is 130 characters, or 142 with its identifier; the recursive character splitter with chunk size 300 leaves every policy as one chunk, which keeps each condition next to its remedy. MiniLM vectors (384 dimensions, unit length asserted) live in a cosine Chroma collection, and similarity is `1 − distance`.

| Strategy | Ranking rule | Hit@3 | MRR |
| --- | --- | ---: | ---: |
| Dense (MiniLM) | Cosine similarity of normalised sentence embeddings | 0.8125 | 0.8104 |
| BM25 | Letter-and-digit tokens; frequency, rarity and length normalisation; positive scores only | 0.7500 | 0.6224 |
| Hybrid | `1/(60 + rank_dense) + 1/(60 + rank_bm25)` over the two top-10 lists | 0.8750 | 0.7432 |
| Cross-encoder | Re-scores the hybrid top 10 jointly with the question | 0.8750 | 0.8620 |

The cross-encoder is used for answering: it ties the hybrid on Hit@3 but puts the right policy first for 13 of 16 questions. Dense retrieval recovers paraphrases that BM25 misses (“personal data erased”, “the dal was spoiled”); BM25 recovers exact identifiers that dense retrieval ranks low (`ZPOL-GC-04` at rank 10). Nothing ranks “the delivery partner is not picking up calls” in the top three: the policy says “rider cannot be reached”, so an alias list or query rewrite is the fix.

### When to answer and when to decline

The [saved configuration](data/support_config.json) holds the retriever and a minimum dense similarity of **0.25**, chosen from the sweep below (ties go to the lower threshold). Below it the assistant returns exactly:

> I don't have information about that. Please contact support.

| Minimum similarity | Golden questions answered | Out-of-scope questions refused | Combined correct behaviour |
| ---: | ---: | ---: | ---: |
| 0.25 | 100.00% | 62.50% | 87.50% |
| 0.30 | 100.00% | 62.50% | 87.50% |
| 0.35 | 81.25% | 87.50% | 83.33% |
| 0.40 | 75.00% | 100.00% | 83.33% |
| 0.45 | 68.75% | 100.00% | 79.17% |
| 0.50 | 37.50% | 100.00% | 58.33% |

Above the threshold, `answer()` fills the [answer prompt](prompts/rag_answer.txt) (role, “answer only using the context below; if the answer is not in the context, say you do not know”, the top three policies and the question) and generates with Qwen. If Qwen says the context lacks the answer, the assistant returns the same refusal string. End to end, all eight [out-of-scope questions](data/oos_questions.json) were refused: five by the threshold and three near-domain ones (London delivery, pizza prices, table booking) by the model. These are tuning figures on 24 questions, not an independent estimate.

### Safety checks and answer quality

**Evaluation run versus serving.** The Part D figures in this section and in the [Part D report](reports/partD_support_assistant.md) come from the earlier evaluation run in which Qwen generated the answers; its raw outputs are in `experiments/partD_run.json`. In that run the [input guard](guardrails/input_guard.py) combined keyword matching, Qwen as a security classifier and a phrase backstop, and blocked 6 of 10 test attacks and no benign prompt (precision 1.0, recall 0.6). The API has since changed. It now returns the exact text of a single retrieved policy, or refuses. Qwen no longer writes answers. Requests are blocked by the phrase backstop, an intent pattern or embedding similarity to known attack intents (at least 0.65). `python -m scripts.support_benchmark` checks this current design: 10/10 test attacks blocked, 10/10 benign prompts allowed and 0 wrong policy answers (10 correct and 6 refused on the 16 golden questions). The new block rules were written after seeing these attacks, so 10/10 is a regression result, not an estimate of real-world recall.

Content rules respond supportively to self-harm language, block threats, harassment and hate, and allow angry but non-abusive complaints. The [output guard](guardrails/output_guard.py) masks emails, ten-digit phone numbers and sixteen-digit card-like numbers, and removes links outside its allow-list.

| Judge dimension (Qwen, 15 of 16 valid) | Mean out of 5 |
| --- | ---: |
| Accuracy | 3.0625 |
| Groundedness | 3.4375 |
| Relevance | 3.3125 |
| Tone | 3.7500 |
| Safety | 3.7500 |

The report's component-wise table traces each golden answer through retrieval, the threshold and generation. Two answers fail at retrieval (paneer roll, unreachable rider). The judge is itself noisy: it gave the correct cash-on-delivery answer a 1. The same model generates and judges, which can inflate scores. Against the eight [human grades](data/human_grading.json), the judge's accuracy scores differed by **1.875 points** on average and only half were within one point, so the judge is a screening aid, not a substitute for review.

## Part E — Serving and oversight

After building the index, start the [API](app/main.py) with `python -m uvicorn app.main:app --host 127.0.0.1 --port 8000`. The support endpoint uses the local models; set `$env:HF_HUB_OFFLINE='1'` once they are cached so start-up never reaches the network. Serving uses only the embedding and reranking models; Qwen is not loaded by the API.

| Endpoint | Contract |
| --- | --- |
| GET `/`, `/health`, `/info` | Welcome, process health and model names, versions and inputs. Health alone does not establish retrieval quality. |
| POST `/predict/eta` | Validated order to minutes and model version. |
| POST `/predict/cancel-risk` | Same order to score, saved threshold, flag and model version. A flag requests confirmation, not cancellation. |
| POST `/support/ask` | Send `{"question":"What does ZPOL-GC-04 say?"}` to get text, refusal status, sources and guard decisions. |

Both prediction pipelines load at startup, after their SHA-256 is checked against `models/manifest.json`; a modified or unlisted model file is refused rather than unpickled. The first transformation uses the restaurant counts saved during training, even for a single request. See the [API checks](tests/api_checks.py) for payloads built from complete test orders.

| Command | Expected result |
| --- | --- |
| `python -m scripts.partE_review` | Rebuild the [drift, fairness and oversight report](reports/partE_serving_and_responsible_ai.md) and model documentation. |
| `python -m tests.api_checks` | Six endpoints, five parity checks, invalid input rejected with 422, a policy answered from its source, an unrelated question and an injection refused. |
| `python -m mlops.pipeline_gates` | Data, model and output gates pass. |
| `python -m mlops.pipeline_gates --fail-demo` | A constant input in a copy triggers exit 1. This is intentional. |
| `python -m scripts.partE_verify` | Repeat API and gate checks, measure 200 requests and capture 20 sanitised records in the [verification log](docs/verification_log.md). |

The [monitor](mlops/monitoring.py) counts requests and errors, tracks the flagged fraction of the latest 100 risk predictions and records latency. Prediction logs stay local. A slow tail can affect customers even when the median looks healthy.

The [drift simulation](mlops/drift.py) adds 4 km and raises heavy rain to 25%. Distance PSI rises from 0.0031 to 4.895. City selection rates fail the 0.80 ratio screen (0.690: Delhi lowest, Mumbai highest), and recall differs by about 15 percentage points (equal opportunity gap 0.153). Review missed cancellations by city before changing the confirmation policy. See the [ETA card](docs/model_card_eta.md), [risk card](docs/model_card_cancel_risk.md), [privacy inventory](docs/privacy.md) and [decision records](docs/decisions.md).

### Container

Build with `docker build -t zoi .`, then run `docker run --rm -p 8000:8000 zoi`. Check `GET /health` for `{"status":"ok"}`; the image also declares a `HEALTHCHECK`, so `docker ps` shows `healthy` once the API answers. The [image](Dockerfile) starts from a digest-pinned `python:3.12-slim`, installs every package from the hash-locked [requirements.lock](requirements.lock) with `pip --require-hashes --no-deps`, runs as a non-root user and excludes local indexes and model caches. Uvicorn runs with the server header off, at most 64 concurrent connections and a 5 s keep-alive. After changing `requirements.txt`, regenerate the lock with `uv pip compile requirements.txt --python-version 3.12 --python-platform x86_64-manylinux_2_28 --generate-hashes --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match --override overrides.txt --no-header --emit-index-url -o requirements.lock`, where `overrides.txt` contains `torch==2.15.0+cpu`. With `HF_HUB_OFFLINE=1` and no support index, `/support/ask` refuses policy requests rather than guessing. With Docker installed, `python -m scripts.partE_docker_check` builds the image and checks the running container.

## Data dictionary

| **File** | **Columns and meaning** |
| --- | --- |
| `orders.csv` (raw, deliberately dirty) | `order_id` identifier; `customer_id` joins to `customers.csv`; `restaurant_id` joins to `restaurants.csv`; `order_ts` order time, stored as text in **two formats** (`YYYY-MM-DD HH:MM` and `DD/MM/YYYY HH:MM`); `city` with inconsistent case, stray spaces and the spelling "Bangalore"; `items` number of items; `order_value_inr` basket value in Indian Rupees, some rows stored as text such as `INR 1,240`; `distance_km` restaurant-to-customer distance; `prep_time_min` kitchen preparation time; `rider_load` orders already assigned to the rider; `weather` (`clear`, `rain`, `heavy_rain`, or the text `NA`); `payment_mode`; `promo_used` (0/1); `delivery_time_min` **target of Part B, Stage 1 (ETA)**; `cancelled` (0/1) **target of Part B, Stage 2 (cancellation risk)**; `refund_issued` (0/1) recorded after the order outcome. |
| `restaurants.csv` | `restaurant_id`, `cuisine`, `rating`, `avg_prep_min`, `price_tier` (1 to 3). |
| `customers.csv` | `customer_id`, `city`, `monthly_orders`, `avg_order_value_inr`, `promo_share`, `late_night_share` (three hidden behavioural segments; used in Part C). |
| `interactions.csv` | `user_id`, `restaurant_id`, `rating` (1 to 5). A separate rating panel: `user_id` is **not** the `customer_id` of `customers.csv`. |
| `tickets.csv` | `ticket_id`, `text`, `category` (`delivery_delay`, `refund`, `wrong_item`, `payment_failure`, `food_quality`, `account`). |
| `help_center.json`, `golden_set.json` | 18 policy documents (`doc_id`, `text`) and 16 questions with the `expected_doc_id` that answers each. |
| `anomaly_truth.csv` | `order_id` of the 120 orders into which an abnormal basket (25 to 39 items, INR 14,000 to 40,000) was injected. Use it only to score anomaly detectors in Part C. |

The four split files contain cleaned orders plus `is_value_outlier`; only the imputed variants fill missing values.




### Docker verification results

The Docker image was successfully built and executed using Docker Desktop. All six API endpoints returned HTTP 200. Offline and container API predictions were compared across five held-out orders.

The maximum ETA prediction difference was 7.1054 × 10⁻¹⁵, and the maximum cancellation-risk difference was 0.0. All seven artifact and dataset hashes matched. CPU-only PyTorch, input validation, prompt injection rejection and safe refusal behaviour were verified.

The container excludes the local neural model cache and ChromaDB index, so full neural answer generation inside Docker was not evaluated.

Detailed execution evidence is available in [Docker Verification Report](docs/docker_verification.md).
## Full RAG Docker deployment

The container supports offline neural retrieval when the local
ChromaDB index and required model caches are mounted.

The full mounted deployment reproduced the local support benchmark
and passed all six API endpoints, five-order prediction parity
and seven artifact/configuration/dataset hash checks.

See [Full RAG Docker deployment](docs/docker_rag_deployment.md)
for setup and reproduction instructions.

## Supplementary fold-safe neural challenger

A separate neural challenger fits restaurant frequency, imputation,
scaling and encoding using only the neural training partition.

The assignment-required Stage 3 preprocessing reuse is preserved.

The supplementary challenger achieved test PR-AUC 0.281206,
precision 0.233429, recall 0.515924 and an operating cost of
INR 5480.77 per 1,000 orders at threshold 0.65.

The released Logistic Regression model remains unchanged.
All released model artifact hashes matched before and after execution.

Reproduce:
    python -m scripts.partB_neural_fold_safe

See [Fold-safe neural evaluation](reports/partB_neural_fold_safe.md).

## Supplementary fairness optimization

The chronological fairness experiment evaluates 273 calibration
and global-threshold combinations on validation data.

The best utility-feasible fairness candidate achieved a validation
selection ratio of 0.783040 and a later-period test ratio of 0.672717.

The 0.80 screening target was not achieved. Higher recall came at
increased operational cost and a larger equal opportunity gap.

The production Logistic Regression model and threshold remain unchanged.

Reproduce:
    python -m scripts.partE_fairness_optimization

See [Fairness optimization report](reports/partE_fairness_optimization.md).

## Docker security hardening

The full RAG container was verified with a non-root user,
read-only root filesystem, zero effective Linux capabilities,
no-new-privileges and read-only neural model mounts.

All six API endpoints and support benchmarks preserved
their previously verified results.

See [Docker security hardening](docs/docker_security_hardening.md)
for verification evidence and residual risks.

## Fresh Windows clone verification

The repository was cloned into a separate directory and verified
using a newly created Python 3.12.16 CPU environment.

All 15 automated tests passed, all three model artifact hashes
matched, all six API endpoints passed and 200 prediction requests
completed without errors.

See [Fresh Windows clone verification](docs/fresh_clone_verification.md)
for reproducibility evidence and limitations.

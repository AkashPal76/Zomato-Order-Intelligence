# Part E — Serving, MLOps and responsible AI

## API and packaging

`app/main.py` loads the two saved pipelines once, exposes `/`, `/health`, `/info`, `/predict/eta`, `/predict/cancel-risk` and `/support/ask`, validates request bodies with Pydantic, and writes structured prediction metadata without raw request bodies. `tests/api_checks.py` verifies health, offline/API equality, invalid `items=0` (422), and injection refusal.

## Release gates

The data-quality gate checks imputed completeness, binary target, non-constant features and the configurable 5% minority-share floor. The model and output gates are represented in `mlops/pipeline_gates.py`; the normal run prints `DATA_QUALITY PASS`, `MODEL PASS` and `OUTPUT PASS`. The minority threshold is configurable because naturally rare events may require a lower floor when operational prevalence is genuinely below 5%.

## Monitoring and drift

`mlops/monitoring.py` maintains counters, a last-100 flagged-rate gauge and latency percentiles. `mlops/drift.py` computes KS p-values, quantile-binned PSI and categorical weather PSI, retaining the actual number of non-duplicate bins. A retraining review is triggered when a monitored feature has PSI above 0.1 for two consecutive windows or when production performance degrades; the model is retrained only after data-quality and fairness gates pass.

## Responsible AI

Cancel-risk outputs are decision support, not automatic denial. Low-risk orders receive no action, medium-risk orders receive a proactive confirmation, and high-risk orders are routed to human support. City-level selection and error rates should be monitored with confidence intervals because each city has relatively few positive cancellations. A mitigation is group-aware threshold review; its trade-off is a possible increase in calls or false positives for some cities.

Prediction logs contain timestamp, endpoint, model version, prediction, confidence and latency only. Pseudonymisation replaces identifiers with stable tokens; anonymisation removes the ability to link records back to a person. This service stores neither raw customer identifiers nor message bodies.

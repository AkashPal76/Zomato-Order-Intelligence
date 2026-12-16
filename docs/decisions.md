# Engineering decisions

| Context | Decision | Consequence |
| --- | --- | --- |
| Extreme baskets may be legitimate and are needed for anomaly scoring. | Keep them and fit flags on training orders only. | Models see the long tail; review extremes separately. |
| A missed cancellation costs eight times an unnecessary contact. | Choose the minimum-cost out-of-fold threshold, not the best test score. | Revisit the sweep if costs or prevalence change. |
| One request cannot estimate restaurant frequency. | Ship training counts in each feature transformer. | New restaurants map to zero until refresh. |
| Human ratings apply to a specific set of answers. | Keep the rated extractive baseline and version semantic retrieval separately. | Neural deployment needs independent review. |
| Monitoring needs aggregates, not customer histories. | Omit identifiers and raw bodies. | Investigating individual incidents requires separate authorised systems. |

## Risk register

| Risk | Signal | Owner and response |
| --- | --- | --- |
| Dispatch feed changes | Distance PSI above 0.2 | Data engineering checks units and missingness before retraining. |
| Unequal contact burden | City selection ratio below 0.8 | Operations reviews false positives and capacity before rollout. |
| Unsupported policy answer | Wrong source or low similarity | Support audits examples, refuses and escalates. |
| Malicious model replacement | Hash mismatch | Release owner blocks loading and restores a trusted artifact. |
| Latency spikes | Rising P99 | Service owner checks worker saturation and profiles slow paths. |

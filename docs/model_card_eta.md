# ETA model card

**Intended use:** estimate delivery minutes at order time for customer communication and operations planning. **Training data:** the cleaned, stratified Part A training split; `refund_issued`, `cancelled`, identifiers and the target are excluded. **Metrics:** the Part B report contains the baseline, selected-model RMSE/MAE/R² and city/distance error tables. **Limitations:** weather and operational load are snapshots, extreme baskets are rare, and segment errors can widen with distance. **Ethics:** display uncertainty and do not use ETA to deny service.

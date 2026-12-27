# Model card
- Purpose: rank appointments for reminder calls. Not for diagnosis, refusing care or cancelling.
- Training data: whatever is loaded; the sample is synthetic and says nothing about real patients.
- Features: chosen automatically; identifiers and check-in/out columns excluded by name. Review for other leakage.
- Method: stratified 80/20 split, preprocessing inside pipelines, model chosen by cross-validated F1, seed 42.
- Performance: shown in the app, computed per training run.
- Limits: random split (not time based), scores not calibrated, fixed risk bands.
- Fairness: compare recall and precision across age and gender before real use.

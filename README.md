# Predictive Modeling and Optimization in Logistics Systems

Forecasts last-mile parcel **delivery time (hours)** from a simulated 6,000-shipment
dataset using Linear Regression, Decision Tree, and Random Forest models, then
translates model insights (feature importance) into logistics optimization
recommendations (route planning, traffic-aware dispatch, resource allocation,
SLA/cost risk management).

## Contents
- `model.py` — full pipeline: data simulation, preprocessing, model training,
  5-fold cross-validation, GridSearchCV tuning, evaluation, and plot generation.
- `simulated_logistics_data.csv` — generated dataset (6,000 rows x 10 columns).
- `model_comparison_results.csv` — RMSE / MAE / R² for all models.
- `feature_importance.csv` — Random Forest feature importances.
- `*.png` — RMSE comparison, feature importance, actual-vs-predicted, residual plots.
- `Logistics_Predictive_Modeling_Report.docx` — full written report.

## Run it
```bash
pip install scikit-learn pandas numpy matplotlib
python model.py
```

## Results (test set)
| Model | RMSE (hrs) | MAE (hrs) | R² |
|---|---|---|---|
| Linear Regression | 0.645 | 0.510 | 0.750 |
| Decision Tree | 0.859 | 0.676 | 0.556 |
| Random Forest | 0.697 | 0.544 | 0.708 |
| Random Forest (Tuned) | 0.695 | 0.542 | 0.709 |

"""
Predictive Modeling for Logistics Delivery Time Forecasting
=============================================================
This script simulates a last-mile delivery dataset, trains and compares
three regression models (Linear Regression, Decision Tree, Random Forest),
evaluates them with RMSE / MAE / R^2 using train-test split and k-fold
cross-validation, tunes the best model with GridSearchCV, and produces
plots + a feature-importance-driven optimization discussion.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV, KFold
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# ---------------------------------------------------------------------------
# 1. PROBLEM DEFINITION & DATA SIMULATION
# ---------------------------------------------------------------------------
# Business problem: A regional parcel-delivery company wants to forecast the
# DELIVERY TIME (in hours, from dispatch to customer receipt) for a shipment
# before it leaves the depot, so that dispatchers can set accurate customer
# ETAs, flag likely-late shipments, and re-balance courier workload.
#
# Target variable : delivery_time_hours (continuous)
# Features        : distance_km, package_weight_kg, num_stops_on_route,
#                    traffic_index (0-10), depot_congestion (0-10),
#                    weather_severity (0-3), is_peak_season (0/1),
#                    vehicle_type (van/bike/truck), driver_experience_years

N = 6000

distance_km = np.round(np.random.gamma(shape=3.0, scale=6.0, size=N) + 1, 2)
package_weight_kg = np.round(np.random.exponential(scale=4.0, size=N) + 0.2, 2)
num_stops_on_route = np.random.poisson(lam=6, size=N) + 1
traffic_index = np.clip(np.random.normal(5, 2, size=N), 0, 10).round(2)
depot_congestion = np.clip(np.random.normal(4, 2, size=N), 0, 10).round(2)
weather_severity = np.random.choice([0, 1, 2, 3], size=N, p=[0.55, 0.25, 0.15, 0.05])
is_peak_season = np.random.choice([0, 1], size=N, p=[0.75, 0.25])
vehicle_type = np.random.choice(["bike", "van", "truck"], size=N, p=[0.3, 0.5, 0.2])
driver_experience_years = np.clip(np.random.exponential(scale=4, size=N), 0, 25).round(1)

vehicle_speed_factor = pd.Series(vehicle_type).map({"bike": 1.6, "van": 1.0, "truck": 1.25}).values

# Ground-truth generating process (nonlinear + noise) the models must recover
base_time = (
    0.055 * distance_km * vehicle_speed_factor
    + 0.18 * num_stops_on_route
    + 0.05 * package_weight_kg
    + 0.12 * traffic_index
    + 0.08 * depot_congestion
    + 0.35 * weather_severity
    + 0.6 * is_peak_season
    - 0.03 * driver_experience_years
    + 0.01 * (distance_km * traffic_index) / 10   # interaction: distance x traffic
)
noise = np.random.normal(0, 0.6, size=N)
delivery_time_hours = np.clip(base_time + noise, 0.3, None).round(2)

df = pd.DataFrame({
    "distance_km": distance_km,
    "package_weight_kg": package_weight_kg,
    "num_stops_on_route": num_stops_on_route,
    "traffic_index": traffic_index,
    "depot_congestion": depot_congestion,
    "weather_severity": weather_severity,
    "is_peak_season": is_peak_season,
    "vehicle_type": vehicle_type,
    "driver_experience_years": driver_experience_years,
    "delivery_time_hours": delivery_time_hours,
})

df.to_csv("simulated_logistics_data.csv", index=False)
print("Dataset shape:", df.shape)
print(df.head())
print(df.describe(include="all").T)

# ---------------------------------------------------------------------------
# 2. MODEL SELECTION AND IMPLEMENTATION
# ---------------------------------------------------------------------------
X = df.drop(columns=["delivery_time_hours"])
y = df["delivery_time_hours"]

numeric_features = ["distance_km", "package_weight_kg", "num_stops_on_route",
                     "traffic_index", "depot_congestion", "weather_severity",
                     "is_peak_season", "driver_experience_years"]
categorical_features = ["vehicle_type"]

preprocessor = ColumnTransformer(transformers=[
    ("num", StandardScaler(), numeric_features),
    ("cat", OneHotEncoder(drop="first"), categorical_features),
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE
)

models = {
    "Linear Regression": LinearRegression(),
    "Decision Tree": DecisionTreeRegressor(max_depth=8, random_state=RANDOM_STATE),
    "Random Forest": RandomForestRegressor(n_estimators=200, max_depth=12, random_state=RANDOM_STATE),
}

results = []
kfold = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

fitted_pipelines = {}
for name, model in models.items():
    pipe = Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])
    pipe.fit(X_train, y_train)
    fitted_pipelines[name] = pipe

    preds = pipe.predict(X_test)
    rmse = mean_squared_error(y_test, preds) ** 0.5
    mae = mean_absolute_error(y_test, preds)
    r2 = r2_score(y_test, preds)

    cv_scores = cross_val_score(pipe, X_train, y_train, cv=kfold, scoring="neg_root_mean_squared_error")
    cv_rmse_mean = -cv_scores.mean()
    cv_rmse_std = cv_scores.std()

    results.append({
        "Model": name,
        "Test RMSE": round(rmse, 3),
        "Test MAE": round(mae, 3),
        "Test R2": round(r2, 3),
        "CV RMSE (mean)": round(cv_rmse_mean, 3),
        "CV RMSE (std)": round(cv_rmse_std, 3),
    })

results_df = pd.DataFrame(results)
print("\nModel comparison:\n", results_df)
results_df.to_csv("model_comparison_results.csv", index=False)

# ---------------------------------------------------------------------------
# 3. HYPERPARAMETER TUNING ON BEST MODEL (Random Forest)
# ---------------------------------------------------------------------------
param_grid = {
    "model__n_estimators": [100, 200, 300],
    "model__max_depth": [8, 12, 16, None],
    "model__min_samples_leaf": [1, 2, 4],
}

rf_pipe = Pipeline(steps=[("preprocessor", preprocessor),
                          ("model", RandomForestRegressor(random_state=RANDOM_STATE))])

grid_search = GridSearchCV(
    rf_pipe, param_grid, cv=3, scoring="neg_root_mean_squared_error", n_jobs=-1
)
grid_search.fit(X_train, y_train)

best_model = grid_search.best_estimator_
best_preds = best_model.predict(X_test)
best_rmse = mean_squared_error(y_test, best_preds) ** 0.5
best_mae = mean_absolute_error(y_test, best_preds)
best_r2 = r2_score(y_test, best_preds)

print("\nBest hyperparameters:", grid_search.best_params_)
print(f"Tuned Random Forest -> RMSE: {best_rmse:.3f}, MAE: {best_mae:.3f}, R2: {best_r2:.3f}")

tuned_row = pd.DataFrame([{
    "Model": "Random Forest (Tuned)",
    "Test RMSE": round(best_rmse, 3),
    "Test MAE": round(best_mae, 3),
    "Test R2": round(best_r2, 3),
    "CV RMSE (mean)": round(-grid_search.best_score_, 3),
    "CV RMSE (std)": np.nan,
}])
results_df = pd.concat([results_df, tuned_row], ignore_index=True)
results_df.to_csv("model_comparison_results.csv", index=False)
print("\nFinal comparison table:\n", results_df)

with open("best_params.txt", "w") as f:
    f.write(str(grid_search.best_params_))

# ---------------------------------------------------------------------------
# 4. FEATURE IMPORTANCE (drives optimization discussion)
# ---------------------------------------------------------------------------
feature_names = (numeric_features +
                  list(best_model.named_steps["preprocessor"]
                       .named_transformers_["cat"].get_feature_names_out(categorical_features)))
importances = best_model.named_steps["model"].feature_importances_
fi_df = pd.DataFrame({"feature": feature_names, "importance": importances}).sort_values(
    "importance", ascending=False
)
fi_df.to_csv("feature_importance.csv", index=False)
print("\nFeature importances:\n", fi_df)

# ---------------------------------------------------------------------------
# 5. PLOTS
# ---------------------------------------------------------------------------
plt.figure(figsize=(7, 5))
bars = plt.barh(results_df["Model"], results_df["Test RMSE"], color="#3b6ea5")
plt.xlabel("Test RMSE (hours)")
plt.title("Model Comparison — Test RMSE (lower is better)")
plt.gca().invert_yaxis()
for b in bars:
    plt.text(b.get_width() + 0.01, b.get_y() + b.get_height()/2,
              f"{b.get_width():.3f}", va="center", fontsize=9)
plt.tight_layout()
plt.savefig("model_rmse_comparison.png", dpi=150)
plt.close()

plt.figure(figsize=(7, 5))
plt.barh(fi_df["feature"], fi_df["importance"], color="#5a9367")
plt.xlabel("Relative Importance")
plt.title("Feature Importance — Tuned Random Forest")
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig("feature_importance.png", dpi=150)
plt.close()

plt.figure(figsize=(6, 6))
plt.scatter(y_test, best_preds, alpha=0.3, s=12, color="#3b6ea5")
lims = [0, max(y_test.max(), best_preds.max()) + 1]
plt.plot(lims, lims, "r--", linewidth=1)
plt.xlabel("Actual Delivery Time (hours)")
plt.ylabel("Predicted Delivery Time (hours)")
plt.title("Actual vs. Predicted — Tuned Random Forest")
plt.tight_layout()
plt.savefig("actual_vs_predicted.png", dpi=150)
plt.close()

# Residuals plot
residuals = y_test.values - best_preds
plt.figure(figsize=(7, 5))
plt.scatter(best_preds, residuals, alpha=0.3, s=12, color="#a56b3b")
plt.axhline(0, color="red", linestyle="--", linewidth=1)
plt.xlabel("Predicted Delivery Time (hours)")
plt.ylabel("Residual (Actual - Predicted)")
plt.title("Residual Plot — Tuned Random Forest")
plt.tight_layout()
plt.savefig("residual_plot.png", dpi=150)
plt.close()

print("\nAll artifacts saved to disk.")

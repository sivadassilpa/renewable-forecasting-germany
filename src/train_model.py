import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from lightgbm import LGBMRegressor
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# load data
df = pd.read_parquet("data/modeling_dataset.parquet")

# choose target
TARGET = "target_solar_generation_t+24"   # change to wind later
df["target_solar_generation_t+24"] = df["target_solar_generation"].shift(-24)
df = df.dropna().reset_index(drop=True)
# drop non-feature columns
drop_cols = [
    "utc_timestamp",
    "target_solar_generation",
    "target_wind_generation",
    "target_solar_generation_t+24"
]

features = [
    col for col in df.columns
    if col not in drop_cols and "target_wind" not in col
]

X = df[features]
y = df[TARGET]

# split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, shuffle=False
)

# model
model = LGBMRegressor(n_estimators=200)
model.fit(X_train, y_train)

# predict
y_pred = model.predict(X_test)

# metrics
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

nmae = mae / (y_test.max() - y_test.min())
nrmse = rmse / (y_test.max() - y_test.min())

r2 = r2_score(y_test, y_pred)

y_pred_baseline = X_test[f"target_solar_generation_lag_1h"]

mae_base = mean_absolute_error(y_test, y_pred_baseline)
rmse_base = np.sqrt(mean_squared_error(y_test, y_pred_baseline))

importance = pd.Series(model.feature_importances_, index=X.columns)
importance = importance.sort_values(ascending=False)

print(f"Baseline MAE: {mae_base:.2f}")
print(f"Baseline RMSE: {rmse_base:.2f}")

print(f"MAE: {mae:.2f}")
print(f"RMSE: {rmse:.2f}")
print(f"NMAE: {nmae:.4f}")
print(f"NRMSE: {nrmse:.4f}")
print(f"R2: {r2:.4f}")

print(importance.head(20))

Path("reports/figures").mkdir(parents=True, exist_ok=True)

plt.figure(figsize=(15,5))
plt.plot(y_test.values[:200], label="Actual")
plt.plot(y_pred[:200], label="Predicted")
plt.legend()
plt.title("Solar Forecast (first 200 points)")
plt.figure(figsize=(15, 5))
plt.plot(y_test.values[:200], label="Actual")
plt.plot(y_pred[:200], label="Predicted")
plt.legend()
plt.title("Solar Forecast: Actual vs Predicted")
plt.tight_layout()
plt.savefig("reports/figures/actual_vs_predicted_solar.png", dpi=150)
plt.close()

Path("reports").mkdir(exist_ok=True)

results = pd.DataFrame([
    {
        "model": "Baseline",
        "MAE": mae_base,
        "RMSE": rmse_base,
    },
    {
        "model": "LightGBM",
        "MAE": mae,
        "RMSE": rmse,
        "NMAE": nmae,
        "NRMSE": nrmse,
        "R2": r2,
    }
])

results.to_csv("reports/results.csv", index=False)
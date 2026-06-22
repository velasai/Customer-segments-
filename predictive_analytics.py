# ============================================================
# Predictive Analytics Using Historical Data
# Thiranex - Skill Development & Future Tech | Task 3
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ─────────────────────────────────────────
# STEP 1: Generate / Load Historical Data
# ─────────────────────────────────────────
np.random.seed(42)
months = np.arange(1, 49)  # 48 months of historical data
sales  = 200 + 15 * months + np.random.normal(0, 30, size=len(months))

df = pd.DataFrame({'Month': months, 'Sales': sales})
print("=== Dataset Preview ===")
print(df.head(10))

# ─────────────────────────────────────────
# STEP 2: Clean & Preprocess Data
# ─────────────────────────────────────────
print("\n=== Missing Values ===")
print(df.isnull().sum())

print("\n=== Basic Statistics ===")
print(df.describe())

# Fill missing values if any (for real datasets)
df.fillna(df.mean(numeric_only=True), inplace=True)

# ─────────────────────────────────────────
# STEP 3: Build Regression Model
# ─────────────────────────────────────────
X = df[['Month']]
y = df['Sales']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

print("\n=== Model Parameters ===")
print(f"Intercept  : {model.intercept_:.2f}")
print(f"Coefficient: {model.coef_[0]:.2f}")

# ─────────────────────────────────────────
# STEP 4: Evaluate Model Accuracy
# ─────────────────────────────────────────
y_pred = model.predict(X_test)

mae  = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2   = r2_score(y_test, y_pred)

print("\n=== Model Evaluation ===")
print(f"MAE  : {mae:.2f}")
print(f"RMSE : {rmse:.2f}")
print(f"R²   : {r2:.4f}")

# ─────────────────────────────────────────
# STEP 5: Forecast Future Trends
# ─────────────────────────────────────────
future_months = pd.DataFrame({'Month': np.arange(49, 61)})
future_sales  = model.predict(future_months)

forecast_df = pd.DataFrame({
    'Month': future_months['Month'],
    'Predicted Sales': np.round(future_sales, 2)
})

print("\n=== 12-Month Forecast ===")
print(forecast_df.to_string(index=False))

# ─────────────────────────────────────────
# STEP 6: Visualize Predictions
# ─────────────────────────────────────────
plt.figure(figsize=(13, 5))

plt.plot(df['Month'], df['Sales'],
         label='Historical Sales', color='steelblue', alpha=0.7, linewidth=2)

plt.plot(X_train, model.predict(X_train),
         color='green', linestyle='--', linewidth=2, label='Model Fit (Train)')

plt.plot(future_months['Month'], future_sales,
         color='red', marker='o', linewidth=2, label='Forecast (Next 12 Months)')

plt.xlabel('Month', fontsize=12)
plt.ylabel('Sales', fontsize=12)
plt.title('Predictive Analytics: Sales Forecasting Using Linear Regression', fontsize=14)
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('sales_forecast.png', dpi=150)
plt.show()
print("\n✅ Chart saved as 'sales_forecast.png'")

# ─────────────────────────────────────────
# STEP 7 (Optional): ARIMA Time-Series Model
# ─────────────────────────────────────────
try:
    from statsmodels.tsa.arima.model import ARIMA

    ts_model = ARIMA(df['Sales'], order=(2, 1, 2))
    ts_fit   = ts_model.fit()
    arima_forecast = ts_fit.forecast(steps=12)

    print("\n=== ARIMA 12-Month Forecast ===")
    print(np.round(arima_forecast.values, 2))
except ImportError:
    print("\n[INFO] statsmodels not installed. Skipping ARIMA. Run: pip install statsmodels")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_squared_error, mean_absolute_error, mean_absolute_percentage_error

# =============================
# Load Dataset
# =============================
data = pd.read_csv(r"C:\Users\saraye tel\OneDrive\Desktop\ARCH_Roadmap\Datasets\Tetuan City power consumption.csv")
df = pd.DataFrame(data)

# Handle datetime
df['DateTime'] = pd.to_datetime(df['DateTime'])
df.set_index('DateTime', inplace=True)
df.sort_index(inplace=True)
df = df.asfreq('h')   # hourly frequency

# =============================
# Preprocessing
# =============================
# Combine zones into total power consumption
df["PowerConsumption"] = (
    df["Zone 1 Power Consumption"] +
    df["Zone 2  Power Consumption"] +
    df["Zone 3  Power Consumption"]
)
df.drop(columns=["Zone 1 Power Consumption", "Zone 2  Power Consumption", "Zone 3  Power Consumption"], inplace=True)
df = df.dropna()

# Lag features
def create_lag_features(data, lag_hours):
    for lag in lag_hours:
        data[f'lag_{lag}'] = data['PowerConsumption'].shift(lag)
    return data

lag_hours = [1, 2, 3, 24, 48, 72]
df = create_lag_features(df, lag_hours)
df = df.dropna()

# Rolling mean features
def create_rolling_mean_features(data, window_sizes):
    for window in window_sizes:
        data[f'rolling_mean_{window}'] = data['PowerConsumption'].rolling(window=window).mean()
    return data

window_sizes = [3, 6, 12, 24]
df = create_rolling_mean_features(df, window_sizes)
df = df.dropna()

# =============================
# Train-Test Split (80/20 time-based)
# =============================
split_index = int(len(df) * 0.8)
train = df.iloc[:split_index]
test = df.iloc[split_index:]

X_train = train.drop(columns=['PowerConsumption'])
y_train = train['PowerConsumption']
X_test = test.drop(columns=['PowerConsumption'])
y_test = test['PowerConsumption']

# Feature scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# =============================
# Models
# =============================
models = {
    "LinearRegression": LinearRegression(),
    "RandomForestRegressor": RandomForestRegressor(),
    "GradientBoostingRegressor": GradientBoostingRegressor(),
    "ARIMA": ARIMA(endog=y_train, order=(5, 1, 0)),
}

# =============================
# Training + Evaluation
# =============================
for name, model in models.items():
    print("="*50)
    print(f"Model: {name}")

    if name == "ARIMA":
        model_fit = model.fit()
        pred = model_fit.forecast(steps=len(y_test))
    else:
        model.fit(X_train, y_train)
        pred = model.predict(X_test)

    mse = mean_squared_error(y_test, pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, pred)
    mape = mean_absolute_percentage_error(y_test, pred)

    print(f"MSE: {mse:.4f}, RMSE: {rmse:.4f}, MAE: {mae:.4f}, MAPE: {mape:.4f}")

    # Plot Actual vs Predicted
    plt.figure(figsize=(12, 6))
    plt.plot(y_test.index, y_test, label="Actual", color="blue")
    plt.plot(y_test.index, pred, label="Predicted", color="red")
    plt.title(f"Actual vs Predicted - {name}")
    plt.xlabel("Time")
    plt.ylabel("Power Consumption (scaled)")
    plt.legend()
    plt.tight_layout()
    plt.show()

    # Residuals plot
    residuals = y_test - pred
    plt.figure(figsize=(10, 6))
    plt.scatter(pred, residuals)
    plt.axhline(0, color='red', linestyle='--')
    plt.title(f'Residuals Plot - {name}')
    plt.xlabel('Predicted Values')
    plt.ylabel('Residuals')
    plt.tight_layout()
    plt.show()

# =============================
# Feature Importance (Tree Models)
# =============================
for name in ["RandomForestRegressor", "GradientBoostingRegressor"]:
    model = models[name]
    model.fit(X_train, y_train)
    importances = model.feature_importances_
    feature_names = train.drop(columns=['PowerConsumption']).columns

    feature_importance_df = pd.DataFrame({'Feature': feature_names, 'Importance': importances})
    feature_importance_df = feature_importance_df.sort_values(by='Importance', ascending=False).head(10)

    plt.figure(figsize=(8, 6))
    sns.barplot(x='Importance', y='Feature', data=feature_importance_df)
    plt.title(f'Top 10 Feature Importances - {name}')
    plt.tight_layout()
    plt.show()
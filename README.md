# ⚡ Energy Consumption Forecasting – Tetuan City  

This project focuses on forecasting hourly **energy consumption** for Tetuan City using historical power consumption data. The dataset includes power consumption across 3 different zones, along with weather-related features like temperature, humidity, and wind speed.  

The goal was to build a model that accurately predicts future energy consumption, which is essential for:  
- Optimizing energy usage  
- Improving demand forecasting  
- Reducing energy waste  

---

## 📂 Dataset  
- **Source**: [Tetuan City Power Consumption Dataset]
- **Features**:  
  - Zone-wise power consumption (Zone 1, Zone 2, Zone 3)  
  - Temperature, Humidity, Wind Speed  
  - Datetime column  

---

## ⚙️ Data Preprocessing  
- Converted **DateTime** to proper datetime format and set it as index  
- Combined the 3 zone columns into one **total power consumption** column  
- Created **lag features** (1h, 2h, 3h, 24h, 48h, 72h) to capture temporal dependencies  
- Created **rolling mean features** (3h, 6h, 12h, 24h) for trend smoothing  
- Standardized features using `StandardScaler`  
- Split data chronologically:  
  - Train → **2017**  
  - Test → **2017**  

---

## 🧠 Models Used  
- **RandomForestRegressor** 🌲  
- **GradientBoostingRegressor** 🌟  
- **Gaussian Naive Bayes**  
- **Linear Regression** (baseline model)  
- **ARIMA** (time-series forecasting model)  

---

## 📊 Evaluation Metrics  
Each model was evaluated on:  
- **MSE (Mean Squared Error)**  
- **RMSE (Root Mean Squared Error)**  
- **MAE (Mean Absolute Error)**  
- **MAPE (Mean Absolute Percentage Error)**  

---

## 🔍 Results  
- **RandomForest** and **GradientBoosting** provided the most reliable results.  
- **ARIMA** worked well for sequential time-series forecasting.  
- **Linear Regression** struggled due to overfitting with lagged features.  

---

## 📈 Visualizations  
- Residual plots for error analysis  
- ROC-style evaluation for classification-based interpretation  
- Feature importance for tree-based models (Random Forest & Gradient Boosting)  

---

## 🚀 Tech Stack  
- **Python**  
- **Pandas, NumPy, Matplotlib, Seaborn** (data handling & visualization)  
- **scikit-learn** (ML models & metrics)  
- **Statsmodels** (ARIMA)  

---

## 💡 Key Learnings  
- Feature engineering with **lag & rolling windows** significantly improves forecasting accuracy.  
- Tree-based models handle non-linear relationships in energy consumption better.  
- Classical models like **ARIMA** remain strong baselines in time-series forecasting.  

---

## 📌 How to Run  
```bash
git clone https://github.com/yourusername/Energy-Consumption-Forecasting.git
cd Energy-Consumption-Forecasting
pip install -r requirements.txt
python energy_forecasting.py
```

## ✨ Future Improvements

Try LSTM/GRU (Deep Learning) for sequential modeling

Include weather seasonality explicitly (winter/summer consumption trends)

Build a real-time forecasting dashboard

## Author, Mahdiar

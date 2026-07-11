# 📦 End-to-End Sales Forecasting & Demand Intelligence System

A comprehensive data science project that combines **exploratory analysis**, **time-series forecasting**, **anomaly detection**, and **demand segmentation** into an interactive Streamlit dashboard — turning raw transactional data into actionable business intelligence.

---

## 🎯 Project Overview

This project addresses a real-world retail analytics challenge: **How can a business forecast future sales, detect unusual demand patterns, and segment products for smarter inventory planning?**

Starting from the Superstore transactional dataset (~9,800 orders across 4 years), the pipeline progresses through six analytical tasks — each building on the last — and culminates in a deployable, interactive web application.

### Key Capabilities

| Capability | Description |
|---|---|
| **Sales Overview** | KPI dashboard with region/category filters, yearly & monthly trend charts |
| **Time-Series Forecasting** | SARIMA-based forecasts with confidence intervals (benchmarked against Prophet & XGBoost) |
| **Anomaly Detection** | Dual-method detection using Isolation Forest + rolling Z-Score on weekly sales |
| **Demand Segmentation** | KMeans clustering of sub-categories by sales volume, growth, volatility & order value |

---

## 🏗️ Architecture & Methodology

```
train.csv (raw transactions)
    │
    ├─── Task 1: Exploratory Data Analysis
    │       └─ Region/category breakdowns, seasonality, shipping analysis
    │
    ├─── Task 2: Time-Series Decomposition
    │       └─ Trend, seasonality, residual extraction (additive model)
    │
    ├─── Task 3: Forecasting Model Comparison
    │       ├─ SARIMA(1,0,1)(0,1,1,12)  ← Best (lowest MAE/RMSE)
    │       ├─ Facebook Prophet
    │       └─ XGBoost (lag-feature regression)
    │
    ├─── Task 4: Segment-Level Forecasting
    │       └─ Per-category & per-region SARIMA forecasts
    │
    ├─── Task 5: Anomaly Detection
    │       ├─ Isolation Forest (unsupervised, 5% contamination)
    │       ├─ Rolling Z-Score (window=8, threshold=2σ)
    │       └─ Cross-dataset validation on vgsales.csv
    │
    └─── Task 6: Demand Clustering
            ├─ Feature engineering (total sales, YoY growth, volatility, AOV)
            ├─ KMeans (k=4, elbow-validated)
            └─ PCA visualization & cluster profiling
```

---

## 📊 Datasets

| File | Description | Records |
|---|---|---|
| `train.csv` | Superstore transactional data (orders, sales, regions, categories) | ~9,800 rows |
| `vgsales.csv` | Video game global sales — used for cross-domain anomaly detection validation | ~16,500 rows |

---

## 🚀 Quick Start

### Prerequisites

- Python 3.9+
- pip

### Installation

```bash
# Clone the repository
git clone https://github.com/Mihir-Kumar-Sinha/End-to-End-Sales-Forecasting-Demand-Intelligence-System.git
cd End-to-End-Sales-Forecasting-Demand-Intelligence-System

# Install dependencies
pip install -r requirements.txt
```

### Run the Dashboard

```bash
streamlit run app.py
```

The app will open at `http://localhost:8501` with four interactive pages:

1. **Sales Overview** — Filter by region/category, view KPIs & trend charts
2. **Forecast Explorer** — Select any dimension and forecast horizon (1–3 months)
3. **Anomaly Report** — Weekly anomaly timeline with method-level drill-down
4. **Product Demand Segments** — PCA-reduced cluster map with segment profiles

---

## 📁 Project Structure

```
├── analysis.ipynb          # Full analytical notebook (Tasks 1–6)
├── app.py                  # Streamlit dashboard application
├── train.csv               # Primary sales dataset
├── vgsales.csv             # Secondary dataset for anomaly validation
├── requirements.txt        # Python dependencies
├── summary.pdf             # Project summary report (PDF)
├── summary.docx            # Project summary report (Word)
├── charts/                 # Pre-generated analysis charts
│   ├── task1_*.png         # EDA visualizations
│   ├── task2_*.png         # Time-series decomposition plots
│   ├── task3_*.png         # Forecast comparison charts
│   ├── task4_*.png         # Segment-level forecast charts
│   ├── task5_*.png         # Anomaly detection plots
│   └── task6_*.png         # Clustering & PCA charts
└── README.md               # This file
```

---

## 🔬 Models & Techniques

### Forecasting

| Model | Approach | Performance |
|---|---|---|
| **SARIMA** | Statistical; captures trend + seasonal patterns via differencing & MA terms | ✅ Best MAE/RMSE on held-out test |
| **Prophet** | Additive decomposition with Fourier seasonality | Good baseline, slightly higher error |
| **XGBoost** | Gradient-boosted trees with engineered lag/rolling features | Competitive but requires more tuning |

### Anomaly Detection

- **Isolation Forest**: Unsupervised tree-based method — isolates anomalies by random partitioning (5% contamination rate)
- **Rolling Z-Score**: Statistical method — flags weeks where sales deviate >2σ from an 8-week rolling mean

### Demand Clustering

- **KMeans (k=4)**: Groups sub-categories by total sales, YoY growth rate, sales volatility, and average order value
- **PCA**: Reduces 4D feature space to 2D for intuitive visualization
- **Cluster Profiles**: High-Value/Volatile, Core Revenue Drivers, Emerging Growth, Low-Volume/Stable

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| **Language** | Python 3.9+ |
| **Data Processing** | Pandas, NumPy |
| **Visualization** | Matplotlib, Seaborn, Plotly |
| **Forecasting** | Statsmodels (SARIMA), Prophet, XGBoost |
| **ML / Clustering** | Scikit-learn (KMeans, PCA, Isolation Forest) |
| **Web App** | Streamlit |
| **Notebook** | Jupyter |

---

## 📈 Sample Visualizations

<p align="center">
  <img src="charts/task3_sarima_forecast.png" width="48%" alt="SARIMA Forecast" />
  <img src="charts/task5_isolation_forest_anomalies.png" width="48%" alt="Anomaly Detection" />
</p>
<p align="center">
  <img src="charts/task6_cluster_scatter.png" width="48%" alt="Demand Clusters" />
  <img src="charts/task2_decomposition.png" width="48%" alt="Time Series Decomposition" />
</p>

---

## 🌐 Deployment

This app is ready for deployment on **Streamlit Community Cloud**:

1. Push this repository to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect your GitHub repo and point to `app.py`
4. Deploy — the app will install dependencies from `requirements.txt` automatically

---

## 👤 Author

**Mihir Kumar Sinha**

---

## 📄 License

This project is open-source and available for educational and portfolio purposes.

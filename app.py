"""
Sales Forecasting & Demand Intelligence Dashboard
--------------------------------------------------
Streamlit app for the End-to-End Sales Forecasting & Demand Intelligence System project.

Run locally:
    streamlit run app.py

Deploy: push this folder (with train.csv and requirements.txt) to a GitHub repo and
deploy on Streamlit Community Cloud (share.streamlit.io), pointing it at app.py.
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.ensemble import IsolationForest
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.statespace.sarimax import SARIMAX

st.set_page_config(page_title="Sales Forecasting & Demand Intelligence", layout="wide")

# SARIMA order chosen via grid search in analysis.ipynb (Task 3) — kept in sync here
SARIMA_ORDER = (1, 0, 1)
SARIMA_SEASONAL_ORDER = (0, 1, 1, 12)


# ---------------------------------------------------------------------------
# Data loading & caching
# ---------------------------------------------------------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("train.csv")
    df["Order Date"] = pd.to_datetime(df["Order Date"], dayfirst=True)
    df["Ship Date"] = pd.to_datetime(df["Ship Date"], dayfirst=True)
    df["Year"] = df["Order Date"].dt.year
    df["Month"] = df["Order Date"].dt.month
    df["Quarter"] = df["Order Date"].dt.quarter
    return df


def season(month):
    if month in [12, 1, 2]:
        return "Winter"
    elif month in [3]:
        return "Spring"
    elif month in [4, 5, 6]:
        return "Summer"
    elif month in [7, 8, 9]:
        return "Rainy"
    else:
        return "Autumn"


@st.cache_data
def get_monthly_series(df, category=None, region=None):
    d = df
    if category and category != "All":
        d = d[d["Category"] == category]
    if region and region != "All":
        d = d[d["Region"] == region]
    return d.set_index("Order Date").resample("ME")["Sales"].sum()


@st.cache_data
def get_weekly_series(df):
    return df.set_index("Order Date").resample("W")["Sales"].sum().reset_index()


@st.cache_resource
def fit_sarima(series_values, series_index_str):
    # series passed as plain values + index to keep the cache key hashable
    series = pd.Series(series_values, index=pd.to_datetime(series_index_str))
    series = series.asfreq("ME")
    model = SARIMAX(series, order=SARIMA_ORDER, seasonal_order=SARIMA_SEASONAL_ORDER,
                     enforce_stationarity=False, enforce_invertibility=False)
    return model.fit(disp=False)


@st.cache_data
def run_anomaly_detection(df):
    weekly = get_weekly_series(df).copy()

    iso = IsolationForest(contamination=0.05, random_state=42)
    weekly["anomaly_iforest"] = iso.fit_predict(weekly[["Sales"]]) == -1

    window = 8
    weekly["rolling_mean"] = weekly["Sales"].rolling(window=window, min_periods=3).mean()
    global_std = weekly["Sales"].std()
    weekly["z_score"] = (weekly["Sales"] - weekly["rolling_mean"]) / global_std
    weekly["anomaly_zscore"] = weekly["z_score"].abs() > 2

    return weekly


@st.cache_data
def run_clustering(df):
    total_sales = df.groupby("Sub-Category")["Sales"].sum()

    yearly = df.groupby(["Sub-Category", "Year"])["Sales"].sum().reset_index()

    def yoy_growth(g):
        g = g.sort_values("Year")
        return g["Sales"].pct_change().mean() * 100

    growth = yearly.groupby("Sub-Category").apply(yoy_growth, include_groups=False)

    monthly = (df.set_index("Order Date")
                 .groupby("Sub-Category").resample("ME")["Sales"].sum().reset_index())
    volatility = monthly.groupby("Sub-Category")["Sales"].std()

    avg_order_value = df.groupby("Sub-Category")["Sales"].mean()

    features = pd.DataFrame({
        "Total_Sales": total_sales,
        "Growth_Rate_%": growth,
        "Volatility": volatility,
        "Avg_Order_Value": avg_order_value,
    })

    X_scaled = StandardScaler().fit_transform(features)
    kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
    features["Cluster"] = kmeans.fit_predict(X_scaled)

    pca = PCA(n_components=2)
    coords = pca.fit_transform(X_scaled)
    features["PCA1"], features["PCA2"] = coords[:, 0], coords[:, 1]

    cluster_means = features.groupby("Cluster")[["Total_Sales", "Growth_Rate_%", "Volatility"]].mean()
    order_by_value = cluster_means["Avg_Order_Value"] if "Avg_Order_Value" in cluster_means else None

    # Label clusters by relative characteristics rather than hardcoded IDs,
    # so labels stay sensible even if cluster numbering shifts on a re-run.
    label_map = {}
    means = features.groupby("Cluster").mean(numeric_only=True)
    for cid, row in means.iterrows():
        if row["Avg_Order_Value"] > means["Avg_Order_Value"].median() * 1.5:
            label_map[cid] = "High-Value, High-Growth, Volatile"
        elif row["Total_Sales"] > means["Total_Sales"].median() * 1.3:
            label_map[cid] = "High-Volume, Core Revenue Drivers"
        elif row["Growth_Rate_%"] > means["Growth_Rate_%"].quantile(0.75):
            label_map[cid] = "Small but Rapidly Growing (Emerging)"
        else:
            label_map[cid] = "Low-Volume, Stable Demand"

    features["Cluster_Label"] = features["Cluster"].map(label_map)
    return features.reset_index().rename(columns={"index": "Sub-Category"})


def evaluate_forecast(actual, predicted):
    actual = np.array(actual, dtype=float)
    predicted = np.array(predicted, dtype=float)
    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    return mae, rmse


# ---------------------------------------------------------------------------
# App layout
# ---------------------------------------------------------------------------
df = load_data()

st.sidebar.title("📦 Sales Forecasting")
page = st.sidebar.radio(
    "Navigate",
    ["1. Sales Overview", "2. Forecast Explorer", "3. Anomaly Report", "4. Product Demand Segments"],
)

# ---------------------------------------------------------------------------
# Page 1 — Sales Overview Dashboard
# ---------------------------------------------------------------------------
if page == "1. Sales Overview":
    st.title("Sales Overview Dashboard")

    col_filter1, col_filter2 = st.columns(2)
    with col_filter1:
        region_filter = st.selectbox("Filter by Region", ["All"] + sorted(df["Region"].unique().tolist()))
    with col_filter2:
        category_filter = st.selectbox("Filter by Category", ["All"] + sorted(df["Category"].unique().tolist()))

    filtered = df.copy()
    if region_filter != "All":
        filtered = filtered[filtered["Region"] == region_filter]
    if category_filter != "All":
        filtered = filtered[filtered["Category"] == category_filter]

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Sales", f"${filtered['Sales'].sum():,.0f}")
    col2.metric("Total Orders", f"{filtered['Order ID'].nunique():,}")
    col3.metric("Avg Order Value", f"${filtered['Sales'].mean():,.2f}")

    st.subheader("Total Sales by Year")
    yearly = filtered.groupby("Year")["Sales"].sum()
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(yearly.index.astype(str), yearly.values, color="steelblue")
    ax.set_ylabel("Sales")
    st.pyplot(fig)

    st.subheader("Monthly Sales Trend")
    monthly = filtered.set_index("Order Date").resample("ME")["Sales"].sum()
    fig2, ax2 = plt.subplots(figsize=(10, 4))
    ax2.plot(monthly.index, monthly.values, marker="o", color="darkorange")
    ax2.set_ylabel("Sales")
    st.pyplot(fig2)

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Sales by Region")
        by_region = df.groupby("Region")["Sales"].sum().sort_values(ascending=False)
        fig3, ax3 = plt.subplots(figsize=(5, 4))
        ax3.bar(by_region.index, by_region.values, color="seagreen")
        st.pyplot(fig3)
    with col_b:
        st.subheader("Sales by Category")
        by_cat = df.groupby("Category")["Sales"].sum().sort_values(ascending=False)
        fig4, ax4 = plt.subplots(figsize=(5, 4))
        ax4.bar(by_cat.index, by_cat.values, color="indianred")
        st.pyplot(fig4)

# ---------------------------------------------------------------------------
# Page 2 — Forecast Explorer
# ---------------------------------------------------------------------------
elif page == "2. Forecast Explorer":
    st.title("Forecast Explorer")
    st.caption("Forecasts use SARIMA — the best-performing model on the held-out test months in Task 3.")

    dim = st.selectbox("Select dimension", ["Category", "Region"])
    if dim == "Category":
        options = ["All"] + sorted(df["Category"].unique().tolist())
        selection = st.selectbox("Select Category", options)
        series = get_monthly_series(df, category=selection)
    else:
        options = ["All"] + sorted(df["Region"].unique().tolist())
        selection = st.selectbox("Select Region", options)
        series = get_monthly_series(df, region=selection)

    horizon = st.slider("Forecast horizon (months ahead)", 1, 3, 3)

    if len(series) < 24:
        st.warning("Not enough monthly history for this selection to fit a seasonal model reliably.")
    else:
        train_series = series[:-3]
        test_series = series[-3:]

        fitted = fit_sarima(train_series.values.tolist(), train_series.index.astype(str).tolist())
        forecast_obj = fitted.get_forecast(steps=horizon)
        forecast_mean = forecast_obj.predicted_mean
        forecast_ci = forecast_obj.conf_int(alpha=0.05)

        mae, rmse = evaluate_forecast(test_series.values[:horizon], forecast_mean.values[:horizon])

        fig, ax = plt.subplots(figsize=(11, 5))
        ax.plot(train_series.index, train_series.values, label="Train (actual)", color="steelblue")
        ax.plot(test_series.index, test_series.values, label="Test (actual)", color="black", marker="o")
        ax.plot(forecast_mean.index, forecast_mean.values, label="Forecast", color="orange", marker="o")
        ax.fill_between(forecast_ci.index, forecast_ci.iloc[:, 0], forecast_ci.iloc[:, 1],
                         color="orange", alpha=0.2, label="95% CI")
        ax.set_title(f"SARIMA Forecast — {dim}: {selection}")
        ax.set_ylabel("Sales")
        ax.legend()
        st.pyplot(fig)

        st.subheader("Forecast values")
        st.dataframe(pd.DataFrame({
            "Date": forecast_mean.index.date,
            "Forecast": forecast_mean.values.round(2),
            "Lower 95% CI": forecast_ci.iloc[:, 0].values.round(2),
            "Upper 95% CI": forecast_ci.iloc[:, 1].values.round(2),
        }))

        col1, col2 = st.columns(2)
        col1.metric("MAE (on held-out months)", f"{mae:,.2f}")
        col2.metric("RMSE (on held-out months)", f"{rmse:,.2f}")

# ---------------------------------------------------------------------------
# Page 3 — Anomaly Report
# ---------------------------------------------------------------------------
elif page == "3. Anomaly Report":
    st.title("Anomaly Report")
    st.caption("Weekly sales checked with two independent methods: Isolation Forest and rolling Z-Score.")

    weekly_anom = run_anomaly_detection(df)

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(weekly_anom["Order Date"], weekly_anom["Sales"], color="steelblue", linewidth=1, label="Weekly Sales")
    iso_pts = weekly_anom[weekly_anom["anomaly_iforest"]]
    z_pts = weekly_anom[weekly_anom["anomaly_zscore"]]
    ax.scatter(iso_pts["Order Date"], iso_pts["Sales"], color="red", marker="x", s=90,
               label="Isolation Forest anomaly", zorder=5)
    ax.scatter(z_pts["Order Date"], z_pts["Sales"], color="purple", marker="D", s=60,
               label="Z-Score anomaly", zorder=5)
    ax.set_title("Weekly Sales — Detected Anomalies")
    ax.set_ylabel("Sales")
    ax.legend()
    st.pyplot(fig)

    st.subheader("Detected anomaly weeks")
    method = st.radio("Method", ["Isolation Forest", "Z-Score", "Both (agreement only)"], horizontal=True)
    if method == "Isolation Forest":
        table = weekly_anom[weekly_anom["anomaly_iforest"]][["Order Date", "Sales"]]
    elif method == "Z-Score":
        table = weekly_anom[weekly_anom["anomaly_zscore"]][["Order Date", "Sales", "z_score"]]
    else:
        table = weekly_anom[weekly_anom["anomaly_iforest"] & weekly_anom["anomaly_zscore"]][["Order Date", "Sales"]]
    st.dataframe(table.reset_index(drop=True))

# ---------------------------------------------------------------------------
# Page 4 — Product Demand Segments
# ---------------------------------------------------------------------------
elif page == "4. Product Demand Segments":
    st.title("Product Demand Segments")
    st.caption("Sub-categories clustered by total sales, growth rate, volatility and average order value.")

    clustered = run_clustering(df)

    fig, ax = plt.subplots(figsize=(9, 6))
    scatter = ax.scatter(clustered["PCA1"], clustered["PCA2"], c=clustered["Cluster"], cmap="tab10", s=120)
    for _, row in clustered.iterrows():
        ax.annotate(row["Sub-Category"], (row["PCA1"], row["PCA2"]), fontsize=8,
                    xytext=(4, 4), textcoords="offset points")
    ax.set_title("Sub-Category Demand Clusters (PCA-reduced)")
    st.pyplot(fig)

    st.subheader("Sub-categories by cluster")
    st.dataframe(
        clustered[["Sub-Category", "Cluster", "Cluster_Label", "Total_Sales", "Growth_Rate_%",
                   "Volatility", "Avg_Order_Value"]]
        .sort_values("Cluster")
        .round(1)
        .reset_index(drop=True)
    )

st.sidebar.markdown("---")
st.sidebar.caption("End-to-End Sales Forecasting & Demand Intelligence System")

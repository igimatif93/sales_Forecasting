"""
Sales Forecasting & Demand Intelligence Dashboard
Streamlit app for Superstore sales data - Task 7 of the internship project.
Run locally with:  streamlit run app.py
"""
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.ensemble import IsolationForest
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

st.set_page_config(page_title="Sales Forecasting Dashboard", layout="wide")


@st.cache_data
def load_data():
    df = pd.read_csv("train.csv", encoding="latin1")
    df["Order Date"] = pd.to_datetime(df["Order Date"], format="%d-%m-%Y")
    df["Ship Date"] = pd.to_datetime(df["Ship Date"], format="%d-%m-%Y")
    df["Month"] = df["Order Date"].dt.month
    df["Quarter"] = df["Order Date"].dt.quarter
    return df


def make_feats(s):
    d = pd.DataFrame({"y": s.values}, index=s.index)
    for lag in [1, 2, 3]:
        d[f"lag_{lag}"] = s.shift(lag).values
    d["rolling_mean_3"] = s.shift(1).rolling(3).mean().values
    d["month"] = s.index.month
    d["quarter"] = s.index.quarter
    return d


def forecast_series(monthly_series, horizon=3):
    m = monthly_series.asfreq("MS").fillna(0)
    feats = make_feats(m).dropna()
    X, y = feats.drop(columns="y"), feats["y"]
    if len(X) < 8:
        return None, None, None
    X_train, y_train = X.iloc[:-3], y.iloc[:-3]
    X_test, y_test = X.iloc[-3:], y.iloc[-3:]
    model = xgb.XGBRegressor(n_estimators=150, max_depth=3, learning_rate=0.08,
                              objective="reg:squarederror")
    model.fit(X_train, y_train)
    test_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, test_pred)
    rmse = np.sqrt(mean_squared_error(y_test, test_pred))

    model_full = xgb.XGBRegressor(n_estimators=150, max_depth=3, learning_rate=0.08,
                                   objective="reg:squarederror")
    model_full.fit(X, y)
    hist = m.copy()
    preds = []
    for _ in range(horizon):
        next_date = hist.index[-1] + pd.DateOffset(months=1)
        row = pd.DataFrame({
            "lag_1": [hist.iloc[-1]], "lag_2": [hist.iloc[-2]], "lag_3": [hist.iloc[-3]],
            "rolling_mean_3": [hist.iloc[-3:].mean()],
            "month": [next_date.month], "quarter": [next_date.quarter],
        })
        p = model_full.predict(row)[0]
        preds.append((next_date, p))
        hist.loc[next_date] = p
    forecast = pd.Series({d: v for d, v in preds})
    return forecast, mae, rmse


df = load_data()

st.sidebar.title("Sales Forecasting & Demand Intelligence")
page = st.sidebar.radio("Navigate", [
    "1. Sales Overview", "2. Forecast Explorer", "3. Anomaly Report", "4. Demand Segments"
])

# ---------------- Page 1 ----------------
if page.startswith("1"):
    st.title("Sales Overview Dashboard")

    col1, col2 = st.columns(2)
    with col1:
        region_filter = st.multiselect("Region", sorted(df["Region"].unique()),
                                        default=sorted(df["Region"].unique()))
    with col2:
        cat_filter = st.multiselect("Category", sorted(df["Category"].unique()),
                                     default=sorted(df["Category"].unique()))

    fdf = df[df["Region"].isin(region_filter) & df["Category"].isin(cat_filter)]

    yearly = fdf.groupby(fdf["Order Date"].dt.year)["Sales"].sum()
    st.subheader("Total Sales by Year")
    fig, ax = plt.subplots(figsize=(8, 4))
    yearly.plot(kind="bar", ax=ax, color="#4C72B0")
    ax.set_ylabel("Sales ($)")
    st.pyplot(fig)

    st.subheader("Monthly Sales Trend")
    monthly = fdf.set_index("Order Date").resample("MS")["Sales"].sum()
    fig2, ax2 = plt.subplots(figsize=(10, 4))
    monthly.plot(ax=ax2, color="#DD8452")
    ax2.set_ylabel("Sales ($)")
    st.pyplot(fig2)

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Sales by Region")
        st.bar_chart(fdf.groupby("Region")["Sales"].sum())
    with c2:
        st.subheader("Sales by Category")
        st.bar_chart(fdf.groupby("Category")["Sales"].sum())

# ---------------- Page 2 ----------------
elif page.startswith("2"):
    st.title("Forecast Explorer")
    st.caption("Model: XGBoost (selected in Task 3 as the best-performing model by MAE/RMSE/MAPE)")

    dim = st.selectbox("Select dimension", ["Category", "Region"])
    options = sorted(df[dim].unique())
    selection = st.selectbox(f"Select {dim}", options)
    horizon = st.slider("Forecast horizon (months ahead)", 1, 3, 3)

    seg_df = df[df[dim] == selection]
    monthly = seg_df.set_index("Order Date").resample("MS")["Sales"].sum()

    with st.spinner("Training model and generating forecast..."):
        forecast, mae, rmse = forecast_series(monthly, horizon=horizon)

    if forecast is None:
        st.warning("Not enough historical data for this segment to forecast reliably.")
    else:
        fig, ax = plt.subplots(figsize=(10, 5))
        monthly.plot(ax=ax, label="Actual", color="black")
        forecast.plot(ax=ax, label="Forecast", color="red", marker="o")
        ax.legend()
        ax.set_title(f"{selection} — {horizon}-Month Forecast")
        ax.set_ylabel("Sales ($)")
        st.pyplot(fig)

        st.write("**Forecasted values:**")
        st.dataframe(forecast.rename("Forecast ($)").round(2))

        c1, c2 = st.columns(2)
        c1.metric("MAE (test set)", f"${mae:,.0f}")
        c2.metric("RMSE (test set)", f"${rmse:,.0f}")

# ---------------- Page 3 ----------------
elif page.startswith("3"):
    st.title("Anomaly Report")

    weekly = df.set_index("Order Date").resample("W")["Sales"].sum()
    wdf = pd.DataFrame({"sales": weekly.values}, index=weekly.index)

    iso = IsolationForest(contamination=0.05, random_state=42)
    wdf["anomaly_iso"] = iso.fit_predict(wdf[["sales"]])

    wdf["rolling_mean"] = wdf["sales"].rolling(4, min_periods=1).mean()
    wdf["rolling_std"] = wdf["sales"].rolling(4, min_periods=1).std()
    wdf["z_score"] = (wdf["sales"] - wdf["rolling_mean"]) / wdf["rolling_std"]
    wdf["anomaly_z"] = np.where(wdf["z_score"].abs() > 2, -1, 1)

    iso_anom = wdf[wdf["anomaly_iso"] == -1]
    z_anom = wdf[wdf["anomaly_z"] == -1]

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(wdf.index, wdf["sales"], label="Weekly Sales", color="steelblue")
    ax.scatter(iso_anom.index, iso_anom["sales"], color="red", s=80, label="Isolation Forest", zorder=5)
    ax.scatter(z_anom.index, z_anom["sales"], color="orange", s=80, marker="x", label="Z-Score (>2σ)", zorder=5)
    ax.legend()
    ax.set_title("Weekly Sales — Detected Anomalies")
    st.pyplot(fig)

    st.subheader("Detected Anomalies (Isolation Forest)")
    st.dataframe(iso_anom[["sales"]].sort_values("sales", ascending=False).round(2))

    st.caption(f"Isolation Forest flagged {len(iso_anom)} weeks; Z-Score (>2σ, 4-week rolling window) "
               f"flagged {len(z_anom)} weeks. See notebook Task 5 for discussion of why they disagree.")

# ---------------- Page 4 ----------------
else:
    st.title("Product Demand Segments")

    monthly_sub = df.groupby(["Sub-Category", df["Order Date"].dt.to_period("M")])["Sales"].sum().unstack(0)
    feat = pd.DataFrame(index=monthly_sub.columns)
    feat["total_sales"] = monthly_sub.sum()
    feat["sales_volatility"] = monthly_sub.std()

    yearly_sub = df.groupby(["Sub-Category", df["Order Date"].dt.year])["Sales"].sum().unstack(0)

    def cagr(col):
        col = col.dropna()
        if len(col) < 2 or col.iloc[0] == 0:
            return 0
        years = len(col) - 1
        return ((col.iloc[-1] / col.iloc[0]) ** (1 / years) - 1) * 100

    feat["sales_growth"] = yearly_sub.apply(cagr)
    order_counts = df.groupby("Sub-Category").size()
    feat["avg_order_value"] = feat["total_sales"] / order_counts
    feat = feat.fillna(0)

    X = feat[["total_sales", "sales_growth", "sales_volatility", "avg_order_value"]]
    Xs = StandardScaler().fit_transform(X)
    km = KMeans(n_clusters=4, random_state=42, n_init=10).fit(Xs)
    feat["cluster"] = km.labels_

    summary = feat.groupby("cluster")[["total_sales", "sales_growth", "sales_volatility"]].mean()
    sales_rank = summary["total_sales"].rank(ascending=False)
    vol_rank = summary["sales_volatility"].rank(ascending=False)
    growth_rank = summary["sales_growth"].rank(ascending=False)
    labels = {}
    for c, row in summary.iterrows():
        if row["sales_growth"] < 0:
            labels[c] = "Declining Demand"
        elif growth_rank[c] == growth_rank.min():
            labels[c] = "Growing Demand"
        elif sales_rank[c] <= 2 and vol_rank[c] > 2:
            labels[c] = "High Volume, Stable Demand"
        else:
            labels[c] = "Low Volume, Stable Demand" if vol_rank[c] > 2 else "Low Volume, High Volatility"
    feat["cluster_label"] = feat["cluster"].map(labels)

    pca = PCA(n_components=2)
    Xp = pca.fit_transform(Xs)
    fig, ax = plt.subplots(figsize=(9, 7))
    colors = plt.cm.viridis(np.linspace(0, 1, 4))
    for c in range(4):
        mask = feat["cluster"] == c
        ax.scatter(Xp[mask, 0], Xp[mask, 1], s=140, color=colors[c], label=labels[c])
    for i, name in enumerate(feat.index):
        ax.annotate(name, (Xp[i, 0], Xp[i, 1]), fontsize=8, alpha=0.75)
    ax.legend()
    ax.set_title("Product Sub-Category Demand Segments (PCA projection)")
    st.pyplot(fig)

    st.subheader("Sub-Category → Cluster Table")
    st.dataframe(feat[["cluster_label", "total_sales", "sales_growth", "sales_volatility"]]
                 .sort_values("cluster_label").round(1))

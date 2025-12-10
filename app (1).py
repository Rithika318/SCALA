import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.figure_factory as ff
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from pyspark.sql import SparkSession
import datetime

# ============================================================
#  SYNTHETIC DATA GENERATOR
# ============================================================
def generate_synthetic_data(days=90):
    """Generate synthetic hourly power usage and weather data."""
    rng = pd.date_range(
        start=datetime.datetime.now() - datetime.timedelta(days=days),
        periods=days * 24,
        freq="h"
    )

    np.random.seed(42)
    temp = 25 + 7 * np.sin(np.linspace(0, 6 * np.pi, len(rng))) + np.random.normal(0, 1.5, len(rng))
    humidity = 60 + 10 * np.sin(np.linspace(0, 4 * np.pi, len(rng))) + np.random.normal(0, 3, len(rng))
    weekday = rng.dayofweek
    hour = rng.hour

    # Base usage pattern: more during day, less at night
    base_usage = 3 + 2 * (np.sin((hour - 6) / 24 * 2 * np.pi) + 1)
    weekend_factor = np.where(weekday >= 5, 0.8, 1.0)
    noise = np.random.normal(0, 0.3, len(rng))
    usage = np.clip(base_usage * weekend_factor + 0.2 * (temp - 25) + noise, 0.5, None)

    df = pd.DataFrame({
        "datetime": rng,
        "temperature": temp,
        "humidity": humidity,
        "usage_kwh": usage
    })
    return df


# ============================================================
#  MODEL TRAINING FUNCTION
# ============================================================
def train_model(df):
    """Train RandomForest model on power usage."""
    df["hour"] = df["datetime"].dt.hour
    df["dayofweek"] = df["datetime"].dt.dayofweek

    X = df[["temperature", "humidity", "hour", "dayofweek"]]
    y = df["usage_kwh"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    return model, mae, r2


# ============================================================
#  FORECAST FUNCTION
# ============================================================
def forecast_future(model, days=2):
    """Generate next N days forecast."""
    future_rng = pd.date_range(datetime.datetime.now(), periods=days * 24, freq="h")
    temp_future = 25 + 7 * np.sin(np.linspace(0, 4 * np.pi, len(future_rng)))
    humidity_future = 60 + 10 * np.cos(np.linspace(0, 4 * np.pi, len(future_rng)))

    future_df = pd.DataFrame({
        "datetime": future_rng,
        "temperature": temp_future,
        "humidity": humidity_future
    })
    future_df["hour"] = future_df["datetime"].dt.hour
    future_df["dayofweek"] = future_df["datetime"].dt.dayofweek

    future_df["predicted_usage"] = model.predict(future_df[["temperature", "humidity", "hour", "dayofweek"]])
    return future_df


# ============================================================
#  SPARK WEB UI HELPER
# ============================================================
@st.cache_resource
def get_spark_session():
    """Create or reuse a local SparkSession and warm it to bring up Web UI."""
    spark = SparkSession.builder.appName("power-forecast-ui").master("local[*]").getOrCreate()
    spark.range(1).count()  # trigger a job so the UI starts
    return spark


# ============================================================
#  STREAMLIT DASHBOARD
# ============================================================
def main():
    st.set_page_config(page_title="⚡ Power Consumption Forecasting", layout="wide")
    st.markdown("<h1 style='text-align:center;color:#00C3FF;'>⚡ Power Consumption Forecast Dashboard</h1>", unsafe_allow_html=True)

    st.markdown("""
    This interactive dashboard predicts future electricity consumption using **synthetic weather and power data**.
    You can adjust parameters in the sidebar to explore how patterns and forecasts change.
    """)

    # ---------------- Sidebar Controls -----------------
    st.sidebar.header("⚙️ Configuration")
    data_days = st.sidebar.slider("Days of Synthetic Data", 30, 180, 90)
    forecast_days = st.sidebar.slider("Forecast Days", 1, 7, 2)
    spark_ui = st.sidebar.toggle("Start local Spark (Web UI on 4040)", value=False)

    if spark_ui:
        spark = get_spark_session()
        st.info("Spark Web UI: [http://localhost:4040](http://localhost:4040)")
    else:
        spark = None

    with st.spinner("Generating data and training model..."):
        df = generate_synthetic_data(days=data_days)
        model, mae, r2 = train_model(df)
        forecast_df = forecast_future(model, days=forecast_days)

    # ---------------- Metrics -----------------
    col1, col2, col3 = st.columns(3)
    col1.metric("Dataset Hours", f"{len(df):,}")
    col2.metric("MAE", f"{mae:.3f} kWh")
    col3.metric("R² Score", f"{r2:.3f}")

    # ---------------- Historical Usage -----------------
    st.subheader("📈 Historical Power Usage (Synthetic Data)")
    fig_hist = px.line(df.tail(500), x="datetime", y="usage_kwh", title="Recent Power Usage",
                       color_discrete_sequence=["#636EFA"])
    st.plotly_chart(fig_hist, use_container_width=True)

    # ---------------- Forecasted Usage -----------------
    st.subheader(f"🔮 Forecasted Power Consumption (Next {forecast_days} Days)")
    fig_forecast = px.line(forecast_df, x="datetime", y="predicted_usage",
                           title="Predicted Usage", color_discrete_sequence=["#EF553B"])
    st.plotly_chart(fig_forecast, use_container_width=True)

    # ---------------- Peak Load -----------------
    peak_row = forecast_df.loc[forecast_df["predicted_usage"].idxmax()]
    st.success(f"🌞 **Peak Load Forecast:** {peak_row['predicted_usage']:.2f} kWh at {peak_row['datetime']}")

    # ============================================================
    #  ADDITIONAL VISUALIZATIONS
    # ============================================================

    st.subheader("📊 Daily and Weekly Average Usage Patterns")

    df["date"] = df["datetime"].dt.date
    daily_avg = df.groupby("date")["usage_kwh"].mean().reset_index()
    fig_daily = px.bar(daily_avg, x="date", y="usage_kwh",
                       title="Daily Average Power Usage", color_discrete_sequence=["#00CC96"])
    st.plotly_chart(fig_daily, use_container_width=True)

    weekly_avg = df.groupby("dayofweek")["usage_kwh"].mean().reset_index()
    weekly_avg["dayofweek"] = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    fig_weekly = px.bar(weekly_avg, x="dayofweek", y="usage_kwh",
                        title="Average Usage by Day of Week", color_discrete_sequence=["#AB63FA"])
    st.plotly_chart(fig_weekly, use_container_width=True)

    # ---------------- Temperature vs Power -----------------
    st.subheader("🌡️ Temperature vs Power Usage Correlation")
    fig_corr = px.scatter(df, x="temperature", y="usage_kwh",
                          trendline="ols", title="Effect of Temperature on Power Usage",
                          color_discrete_sequence=["#FFA15A"])
    st.plotly_chart(fig_corr, use_container_width=True)

    # ---------------- Hourly Heatmap -----------------
    st.subheader("🔥 Hourly Consumption Heatmap")
    heat_df = df.copy()
    heat_df["day"] = heat_df["datetime"].dt.day
    heat_df["hour"] = heat_df["datetime"].dt.hour
    pivot = heat_df.pivot_table(index="hour", columns="day", values="usage_kwh", aggfunc="mean")

    fig_heat = ff.create_annotated_heatmap(
        z=pivot.values, x=list(pivot.columns), y=list(pivot.index),
        colorscale="Viridis", showscale=True
    )
    st.plotly_chart(fig_heat, use_container_width=True)

    # ---------------- Raw Data -----------------
    with st.expander("🔍 View Raw Data"):
        st.dataframe(df.tail(50))


# ============================================================
#  ENTRY POINT
# ============================================================
if __name__ == "__main__":
    main()
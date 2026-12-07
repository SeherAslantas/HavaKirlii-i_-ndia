
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
from sklearn.decomposition import PCA

# PAGE CONFIG
st.set_page_config(
    page_title="Air Quality Analytics",
    page_icon="🌍",
    layout="wide"
)

# CUSTOM CSS
st.markdown("""
<style>
.stApp {
    background-color: #101827;
    color: white;
}
[data-testid="stMetric"] {
    background-color: #1c293b;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #34445c;
}
h1, h2, h3 {
    color: #38bdf8;
}
</style>
""", unsafe_allow_html=True)

# LOAD MODEL
@st.cache_resource
def load_model():
    model = joblib.load("air_quality_kmeans.pkl")
    features = joblib.load("air_quality_features.pkl")
    medians = joblib.load("air_quality_medians.pkl")
    return model, features, medians

@st.cache_data
def load_data():
    return pd.read_csv("city_day.csv")

model, features, medians = load_model()
df = load_data()

# DATA PREPARATION
df["Date"] = pd.to_datetime(df["Date"])

X = df[features].apply(pd.to_numeric, errors="coerce")
X = X.fillna(medians)

df["cluster"] = model.predict(X)

# HEADER
st.title("🌍 Air Quality Analytics")
st.write(
    "Air pollution analysis and customer-free clustering "
    "with K-Means Machine Learning."
)

st.divider()

# SIDEBAR
st.sidebar.title("Dashboard Filters")

cities = ["All Cities"] + sorted(df["City"].dropna().unique().tolist())

selected_city = st.sidebar.selectbox(
    "Select City",
    cities
)

filtered_df = df.copy()

if selected_city != "All Cities":
    filtered_df = df[df["City"] == selected_city]

# KPI CARDS
st.subheader("Air Quality Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Records", f"{len(filtered_df):,}")
col2.metric("Cities", filtered_df["City"].nunique())
col3.metric("Average AQI", f"{filtered_df['AQI'].mean():.2f}")
col4.metric("Average PM2.5", f"{filtered_df['PM2.5'].mean():.2f}")

st.divider()

# AQI ANALYSIS
st.subheader("📊 Air Quality Analysis")

c1, c2 = st.columns(2)

with c1:
    city_aqi = (
        filtered_df.groupby("City")["AQI"]
        .mean()
        .reset_index()
        .sort_values("AQI", ascending=False)
        .head(15)
    )

    fig = px.bar(
        city_aqi,
        x="City",
        y="AQI",
        title="Average AQI by City",
        color="AQI",
        color_continuous_scale="RdYlGn_r"
    )

    st.plotly_chart(fig, use_container_width=True)

with c2:
    fig = px.histogram(
        filtered_df,
        x="AQI",
        nbins=30,
        title="AQI Distribution",
        color_discrete_sequence=["#38bdf8"]
    )

    st.plotly_chart(fig, use_container_width=True)

st.divider()

# CLUSTER ANALYSIS
st.subheader("🎯 K-Means Clustering Analysis")

c1, c2 = st.columns(2)

with c1:
    cluster_counts = (
        filtered_df["cluster"]
        .value_counts()
        .sort_index()
        .reset_index()
    )

    cluster_counts.columns = ["Cluster", "Count"]

    fig = px.pie(
        cluster_counts,
        names="Cluster",
        values="Count",
        hole=0.45,
        title="Cluster Distribution"
    )

    st.plotly_chart(fig, use_container_width=True)

with c2:
    cluster_stats = (
        filtered_df.groupby("cluster")[["AQI", "PM2.5", "PM10"]]
        .mean()
        .reset_index()
    )

    fig = px.bar(
        cluster_stats,
        x="cluster",
        y=["AQI", "PM2.5", "PM10"],
        barmode="group",
        title="Cluster Comparison"
    )

    st.plotly_chart(fig, use_container_width=True)

st.divider()

# PCA VISUALIZATION

# PCA VISUALIZATION
st.subheader("🔍 PCA Cluster Visualization")

plot_data = filtered_df.copy()

if len(plot_data) > 5000:
    plot_data = plot_data.sample(5000, random_state=42)

# Missing values
plot_X = plot_data[features].apply(pd.to_numeric, errors="coerce")
plot_X = plot_X.fillna(medians)

# PCA
pca = PCA(n_components=2)
pca_result = pca.fit_transform(plot_X)

pca_df = pd.DataFrame({
    "PCA 1": pca_result[:, 0],
    "PCA 2": pca_result[:, 1],
    "Cluster": plot_data["cluster"].astype(str).values
})

fig = px.scatter(
    pca_df,
    x="PCA 1",
    y="PCA 2",
    color="Cluster",
    title="K-Means Clustering with PCA",
    opacity=0.65
)

st.plotly_chart(fig, use_container_width=True)


# NEW PREDICTION
st.subheader("🧪 Predict New Air Quality Data")

st.write("Enter pollution measurements to predict the cluster.")

with st.form("prediction_form"):

    input_values = {}
    col1, col2 = st.columns(2)

    for i, feature in enumerate(features):
        with col1 if i % 2 == 0 else col2:
            input_values[feature] = st.number_input(
                feature,
                min_value=0.0,
                value=float(medians[feature]),
                step=0.1
            )

    submitted = st.form_submit_button(
        "Predict Cluster",
        use_container_width=True
    )

    if submitted:
        input_df = pd.DataFrame([input_values], columns=features)

        prediction = model.predict(input_df)[0]

        st.success(f"Predicted Cluster: {prediction}")

        st.info(
            "Cluster numbers represent groups of similar "
            "air pollution measurements, not direct air quality grades."
        )

st.divider()

st.caption("Air Quality Clustering | K-Means Machine Learning Project")

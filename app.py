from pathlib import Path

import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

st.set_page_config(
    page_title="Isoko Customer Segmentation",
    page_icon="🛒",
    layout="wide"
)

DATA_PATH = Path(__file__).parent / "isoko_customers.csv"

NUMERIC_FEATURES = [
    "Age",
    "MonthlyIncome_RWF",
    "VisitsPerMonth",
    "AvgBasket_RWF",
    "MoMoPayment_Percent",
    "Distance_km",
    "Membership_Months",
]

LOG_FEATURES = ["MonthlyIncome_RWF", "AvgBasket_RWF"]


@st.cache_data
def load_data():
    if not DATA_PATH.exists():
        return None
    return pd.read_csv(DATA_PATH)


def prepare_data(raw):
    missing_columns = [c for c in NUMERIC_FEATURES if c not in raw.columns]
    if missing_columns:
        raise ValueError(
            "The CSV is missing these required columns: "
            + ", ".join(missing_columns)
        )

    data = raw.copy()
    data = data.drop_duplicates().reset_index(drop=True)

    features = data[NUMERIC_FEATURES].copy()
    for column in NUMERIC_FEATURES:
        features[column] = pd.to_numeric(features[column], errors="coerce")
        median = features[column].median()
        features[column] = features[column].fillna(median)

    # The project analysis applies log1p to income and average basket value.
    for column in LOG_FEATURES:
        features[column] = features[column].clip(lower=0)
        features[column] = features[column].map(lambda value: __import__("math").log1p(value))

    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(features)

    model = KMeans(n_clusters=4, random_state=42, n_init=10)
    labels = model.fit_predict(scaled_features)

    result = data.copy()
    result["Customer_Segment"] = ["Cluster " + str(label + 1) for label in labels]
    return result, features, labels


st.title("🛒 Isoko Supermarket Customer Segmentation")
st.write(
    "This dashboard groups customers with similar shopping behaviour "
    "using K-Means clustering."
)

raw_data = load_data()

if raw_data is None:
    st.error(
        "The file `isoko_customers.csv` was not found. "
        "Please make sure it is in the same GitHub repository folder as `app.py`."
    )
    st.stop()

try:
    segmented_data, model_features, cluster_labels = prepare_data(raw_data)
except Exception as error:
    st.error(f"Could not prepare the customer data: {error}")
    st.stop()

st.success("Customer dataset loaded and segmentation completed.")

total_customers = len(segmented_data)
number_of_segments = segmented_data["Customer_Segment"].nunique()

col1, col2, col3 = st.columns(3)
col1.metric("Original records", f"{len(raw_data):,}")
col2.metric("Records after duplicate removal", f"{total_customers:,}")
col3.metric("Customer segments", number_of_segments)

st.subheader("Customer segment sizes")
segment_counts = (
    segmented_data["Customer_Segment"]
    .value_counts()
    .sort_index()
    .rename_axis("Segment")
    .reset_index(name="Number of customers")
)
st.bar_chart(segment_counts.set_index("Segment"))

st.subheader("Segment profile")
profile = segmented_data.groupby("Customer_Segment")[NUMERIC_FEATURES].mean().round(1)
st.dataframe(profile, use_container_width=True)

st.subheader("Customer records")
st.dataframe(segmented_data, use_container_width=True)

csv_data = segmented_data.to_csv(index=False).encode("utf-8")
st.download_button(
    label="Download segmented customer data (CSV)",
    data=csv_data,
    file_name="isoko_customers_segmented.csv",
    mime="text/csv",
)

st.caption(
    "Method: duplicate removal, median imputation, log1p transformation "
    "of income and average basket value, StandardScaler, and K-Means (k=4). "
    "Cluster numbers are algorithm-generated group identifiers."
)

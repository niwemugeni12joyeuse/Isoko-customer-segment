@'
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "isoko_customers.csv"
MODEL_PATH = BASE_DIR / "isoko_model.joblib"

st.set_page_config(page_title="Isoko Customer System", layout="wide")
st.title("Isoko Customer System")

if DATA_PATH.exists():
    df = pd.read_csv(DATA_PATH)
    st.subheader("Customer Dataset Preview")
    st.dataframe(df.head(20), use_container_width=True)
    st.caption(f"Rows: {len(df)} | Columns: {len(df.columns)}")
else:
    st.error(f"Missing `{DATA_PATH.name}` in `{BASE_DIR}`.")
    st.stop()

st.subheader("Model Status")
if MODEL_PATH.exists():
    model = joblib.load(MODEL_PATH)
    st.success(f"Loaded `{MODEL_PATH.name}` successfully.")
else:
    st.info(
        f"`{MODEL_PATH.name}` has not been created yet. "
        "Dataset viewing is active; predictions will enable once the model is saved."
    )
'@ | Out-File -FilePath app.py -Encoding utf8


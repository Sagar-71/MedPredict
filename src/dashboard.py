"""Phase 9: Streamlit dashboard for the recommended model (logistic regression).

Self-contained (fits its own model, same as api_server.py) so `streamlit run
src/dashboard.py` works from a fresh clone without needing the API running
separately. Research/portfolio tool, not a medical device.
"""

import sys
from pathlib import Path

# `streamlit run src/dashboard.py` execs this file directly, which only puts this
# file's own directory (src/) on sys.path, not the project root -- so `from src
# import ...` fails unless the project root is added explicitly first. Doesn't
# affect api_server.py, which is launched via uvicorn's module-import machinery
# instead of a direct file exec.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import streamlit as st

from src import config, data_ingestion, evaluate, train

st.set_page_config(page_title="MedPredict", page_icon="🫀")


@st.cache_resource
def load_pipeline():
    # In-memory download+clean+split, not train.load_train_data() (reads a saved
    # train.csv) -- this must work even if the CLI pipeline has never been run.
    train_df, _ = data_ingestion.get_train_test_data(save=False)
    X, y = train_df[config.FEATURE_COLUMNS], train_df[config.BINARY_TARGET_COLUMN]
    return evaluate.select_final_hyperparameters(train.build_logreg_pipeline(), train.LOGREG_PARAM_GRID, X, y)


def labeled_selectbox(label: str, column: str):
    value_map = config.DATA_DICTIONARY[column]["values"]
    code = st.selectbox(label, options=list(value_map.keys()), format_func=lambda k: f"{value_map[k]}")
    return code


st.title("MedPredict: Heart Disease Risk")
st.caption(
    "Logistic regression trained on the UCI combined 4-site heart disease dataset "
    "(918 rows). Research/portfolio project only -- not a medical device, not "
    "validated for clinical decision-making. See RESULTS.md for methodology, "
    "cross-validated performance, and named limitations."
)

pipeline = load_pipeline()

with st.form("patient_form"):
    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input("Age", min_value=config.FEATURE_BOUNDS["age"][0],
                               max_value=config.FEATURE_BOUNDS["age"][1], value=55)
        sex = labeled_selectbox("Sex", "sex")
        cp = labeled_selectbox("Chest pain type", "cp")
        trestbps = st.number_input("Resting blood pressure (mm Hg)",
                                    min_value=float(config.FEATURE_BOUNDS["trestbps"][0]),
                                    max_value=float(config.FEATURE_BOUNDS["trestbps"][1]), value=130.0)
        chol = st.number_input("Serum cholesterol (mg/dl)",
                                min_value=float(config.FEATURE_BOUNDS["chol"][0]),
                                max_value=float(config.FEATURE_BOUNDS["chol"][1]), value=240.0)
        fbs = labeled_selectbox("Fasting blood sugar > 120 mg/dl", "fbs")

    with col2:
        restecg = labeled_selectbox("Resting ECG", "restecg")
        thalach = st.number_input("Max heart rate achieved",
                                   min_value=float(config.FEATURE_BOUNDS["thalach"][0]),
                                   max_value=float(config.FEATURE_BOUNDS["thalach"][1]), value=150.0)
        exang = labeled_selectbox("Exercise-induced angina", "exang")
        oldpeak = st.number_input("ST depression (oldpeak)",
                                   min_value=float(config.FEATURE_BOUNDS["oldpeak"][0]),
                                   max_value=float(config.FEATURE_BOUNDS["oldpeak"][1]), value=1.0, step=0.1)
        slope = labeled_selectbox("Slope of peak exercise ST segment", "slope")

    submitted = st.form_submit_button("Predict risk")

if submitted:
    row = pd.DataFrame([{
        "age": age, "sex": sex, "cp": cp, "trestbps": trestbps, "chol": chol,
        "fbs": fbs, "restecg": restecg, "thalach": thalach, "exang": exang,
        "oldpeak": oldpeak, "slope": slope,
    }])[config.FEATURE_COLUMNS]

    probability = pipeline.predict_proba(row)[0, 1]

    st.metric("Predicted probability of heart disease", f"{probability:.1%}")
    st.progress(min(max(probability, 0.0), 1.0))
    st.caption(f"Model version: {config.MODEL_VERSION}. Uncalibrated logistic regression "
               "(see RESULTS.md -- calibration was tested and found unnecessary for this model).")

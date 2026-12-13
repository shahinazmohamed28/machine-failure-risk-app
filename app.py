"""Machine Failure Risk Check. Self-contained Streamlit app."""
from pathlib import Path
import tempfile
import zipfile
from urllib.request import urlopen

import joblib
import numpy as np
import pandas as pd
import shap
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

RAW_FEATURES = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
NUMERIC_FEATURES = RAW_FEATURES[1:]
ENGINEERED_FEATURES = ["Temp diff [K]", "Power [W]", "Wear x Torque"]
UCI_ZIP_URL = (
    "https://archive.ics.uci.edu/static/public/601/"
    "ai4i+2020+predictive+maintenance+dataset.zip"
)


def add_features(data):
    data = data.copy()
    data["Temp diff [K]"] = (
        data["Process temperature [K]"] - data["Air temperature [K]"]
    )
    data["Power [W]"] = (
        data["Torque [Nm]"] * data["Rotational speed [rpm]"] * 2 * np.pi / 60
    )
    data["Wear x Torque"] = data["Tool wear [min]"] * data["Torque [Nm]"]
    return data


@st.cache_resource(show_spinner=False)
def load_model_and_background():
    """Fetch UCI data and fit the model once per Streamlit runtime."""
    work_dir = Path(tempfile.mkdtemp(prefix="machine-failure-risk-"))
    zip_path = work_dir / "ai4i2020.zip"
    with urlopen(UCI_ZIP_URL, timeout=60) as response:
        zip_path.write_bytes(response.read())
    with zipfile.ZipFile(zip_path) as archive:
        csv_member = next(
            name for name in archive.namelist()
            if Path(name).name.lower() == "ai4i2020.csv"
        )
        with archive.open(csv_member) as source:
            data = pd.read_csv(source)

    X = data[RAW_FEATURES].copy()
    y = data["Machine failure"].copy()
    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    preprocess = Pipeline([
        ("feature_engineering", FunctionTransformer(add_features, validate=False)),
        ("column_transform", ColumnTransformer([
            ("numeric", StandardScaler(), NUMERIC_FEATURES + ENGINEERED_FEATURES),
            ("type", OneHotEncoder(handle_unknown="ignore"), ["Type"]),
        ])),
    ])
    model = Pipeline([
        ("preprocess", preprocess),
        ("classifier", HistGradientBoostingClassifier(
            class_weight="balanced",
            random_state=42,
            learning_rate=0.05,
            max_iter=200,
            max_depth=None,
            min_samples_leaf=10,
            l2_regularization=0,
        )),
    ])
    model.fit(X_train, y_train)
    background = X_train.sample(50, random_state=42).copy()
    background["Type"] = background["Type"].map({"L": 0, "M": 1, "H": 2})
    return model, background.astype(float)


st.set_page_config(page_title="Machine Failure Risk Check", page_icon="⚙️", layout="centered")
st.title("Machine Failure Risk Check")
st.caption(
    "A machine-learning demo that predicts failure risk from six operating inputs "
    "and explains the individual prediction with SHAP."
)
st.warning(
    "Research demonstration only. The UCI AI4I 2020 dataset is synthetic, so this "
    "model is not validated for real factory safety or maintenance decisions."
)

with st.spinner("Preparing the model on first run. This may take a few minutes..."):
    model, background = load_model_and_background()

with st.form("prediction_form"):
    st.subheader("Operating conditions")
    left_col, right_col = st.columns(2)
    product_type = left_col.selectbox("Product type", ["L", "M", "H"])
    air_temp = right_col.number_input(
        "Air temperature [K]", min_value=280.0, max_value=320.0,
        value=300.0, step=0.1,
    )
    process_temp = left_col.number_input(
        "Process temperature [K]", min_value=280.0, max_value=330.0,
        value=310.0, step=0.1,
    )
    rpm = right_col.number_input(
        "Rotational speed [rpm]", min_value=100.0, max_value=5000.0,
        value=1500.0, step=1.0,
    )
    torque = left_col.number_input(
        "Torque [Nm]", min_value=0.0, max_value=150.0,
        value=40.0, step=0.1,
    )
    wear = right_col.number_input(
        "Tool wear [min]", min_value=0.0, max_value=500.0,
        value=100.0, step=1.0,
    )
    submitted = st.form_submit_button("Predict and explain")

if submitted:
    row = pd.DataFrame([{
        "Type": product_type,
        "Air temperature [K]": air_temp,
        "Process temperature [K]": process_temp,
        "Rotational speed [rpm]": rpm,
        "Torque [Nm]": torque,
        "Tool wear [min]": wear,
    }], columns=RAW_FEATURES)
    risk_score = float(model.predict_proba(row)[0, 1])
    failure_flag = risk_score >= 0.5
    st.subheader("Prediction")
    score_col, class_col = st.columns(2)
    score_col.metric("Model risk score", f"{risk_score:.1%}")
    class_col.metric(
        "Predicted class",
        "Failure risk flagged" if failure_flag else "No failure flagged",
        help="The model uses a 0.50 decision threshold.",
    )
    st.caption("Risk score is the model output, not a calibrated probability of failure.")

    type_codes = {"L": 0, "M": 1, "H": 2}

    def predict_risk_for_shap(values):
        frame = pd.DataFrame(values, columns=RAW_FEATURES)
        frame["Type"] = frame["Type"].round().astype(int).map(
            {code: label for label, code in type_codes.items()}
        )
        return model.predict_proba(frame)[:, 1]

    shap_input = row.copy()
    shap_input["Type"] = shap_input["Type"].map(type_codes)
    explainer = shap.Explainer(
        predict_risk_for_shap, background, algorithm="permutation"
    )
    explanation = explainer(shap_input.astype(float).to_numpy(), max_evals=13)
    contributions = pd.DataFrame({
        "Input feature": RAW_FEATURES,
        "SHAP contribution to risk score": explanation.values[0],
    })
    contributions["Direction"] = np.where(
        contributions["SHAP contribution to risk score"] >= 0,
        "Raises score",
        "Lowers score",
    )
    contributions = contributions.reindex(
        contributions["SHAP contribution to risk score"].abs()
        .sort_values(ascending=False).index
    )
    st.subheader("Why this prediction? (SHAP)")
    st.write(
        "Each contribution shows how this input shifts the model's risk score "
        "relative to its background reference. Positive values raise the score; "
        "negative values lower it."
    )
    st.bar_chart(
        contributions.set_index("Input feature")["SHAP contribution to risk score"]
    )
    st.dataframe(contributions, hide_index=True, width="stretch")
    st.caption("SHAP explains model behavior, not causation. Results inherit the dataset's limitations.")

with st.expander("About the model and data"):
    st.write(
        "Model: class-weighted HistGradientBoosting classifier. Dataset: UCI AI4I "
        "2020 Predictive Maintenance Dataset (10,000 rows). Inputs: product type, "
        "air and process temperatures, rotational speed, torque, and tool wear. "
        "UCI identifies this dataset as synthetic."
    )
    st.markdown(
        "[UCI dataset record](https://archive.ics.uci.edu/dataset/601/"
        "ai4i+2020+predictive+maintenance+dataset)"
)

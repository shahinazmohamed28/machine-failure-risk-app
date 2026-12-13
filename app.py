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


st.set_page_config(
    page_title="Machine Failure Risk Check",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="collapsed",
)
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
:root { --ink:#172b3a; --muted:#617487; --navy:#112f46; --blue:#137c8b; --teal:#18a6a0; --line:#dce7ed; --paper:#f5f8fa; }
html, body, [class*="css"] { font-family:'DM Sans',sans-serif; color:var(--ink); }
.stApp { background:linear-gradient(180deg,#eef5f7 0,#f7f9fb 320px,#f7f9fb 100%); }
.block-container { max-width:1160px; padding-top:2.1rem; padding-bottom:2.8rem; }
header[data-testid="stHeader"] { background:transparent; }
.hero { background:linear-gradient(112deg,#102f48 0%,#12576a 58%,#168b8a 100%); padding:28px 34px; border-radius:18px; color:#fff; box-shadow:0 14px 34px rgba(17,47,70,.16); margin:0 0 22px 0; position:relative; overflow:hidden; }
.hero:after { content:''; position:absolute; width:230px; height:230px; border:1px solid rgba(255,255,255,.13); border-radius:50%; right:42px; top:-120px; box-shadow:0 0 0 30px rgba(255,255,255,.035),0 0 0 60px rgba(255,255,255,.025); }
.eyebrow { color:#9fe3df; letter-spacing:.14em; font-size:11px; font-weight:700; text-transform:uppercase; margin-bottom:8px; }
.hero h1 { font-family:'Manrope',sans-serif; color:white; font-size:30px; line-height:1.15; font-weight:800; margin:0 0 8px 0; }
.hero p { color:#d9edf0; font-size:14px; margin:0; max-width:690px; }
.card-title { font-family:'Manrope',sans-serif; font-weight:800; color:#17364d; font-size:20px; margin:0 0 3px 0; }
.card-subtitle { color:#718395; font-size:13px; margin:0 0 16px 0; }
.input-card { background:#fff; border:1px solid #dce6ec; border-radius:16px; padding:22px 24px 16px; box-shadow:0 7px 22px rgba(25,55,75,.055); }
div[data-testid="stForm"] { border:1px solid #dce6ec; padding:22px 24px 16px; background:#fff; border-radius:16px; box-shadow:0 7px 22px rgba(25,55,75,.055); }
label, div[data-testid="stWidgetLabel"] p { color:#304b5e !important; font-weight:600 !important; font-size:13px !important; }
div[data-baseweb="select"] > div, div[data-baseweb="input"] > div { border-radius:9px; background:#fbfdfe; border-color:#d6e1e8; }
.stButton > button, div[data-testid="stFormSubmitButton"] > button { border:0; background:linear-gradient(100deg,#137c8b,#16a6a0); color:#fff; font-weight:700; border-radius:9px; padding:.62rem 1.2rem; box-shadow:0 5px 14px rgba(19,124,139,.18); }
.stButton > button:hover, div[data-testid="stFormSubmitButton"] > button:hover { border:0; background:#116d7b; color:#fff; }
.result-card { background:#fff; border:1px solid #dce6ec; border-radius:16px; padding:24px 28px; box-shadow:0 7px 22px rgba(25,55,75,.055); min-height:210px; }
.result-label { text-transform:uppercase; letter-spacing:.12em; font-size:11px; color:#718395; font-weight:700; margin-bottom:7px; }
.risk-value { font-family:'Manrope',sans-serif; font-size:58px; line-height:1.05; font-weight:800; letter-spacing:-.04em; color:#16364d; }
.risk-caption { font-size:13px; color:#718395; margin-top:8px; }
.status-pill { display:inline-block; border-radius:999px; padding:8px 13px; font-size:12px; font-weight:700; margin-top:18px; }
.status-low { color:#16734b; background:#e2f5eb; border:1px solid #bee8d0; }
.status-medium { color:#9a6511; background:#fff2d8; border:1px solid #f3dcaa; }
.status-high { color:#a63535; background:#fde8e7; border:1px solid #f2c4c2; }
.result-note { color:#718395; font-size:12px; margin-top:14px; }
.section-heading { font-family:'Manrope',sans-serif; font-weight:800; font-size:20px; color:#17364d; margin:4px 0 5px 0; }
.section-description { font-size:13px; color:#718395; margin:0 0 14px 0; }
.shap-card { background:#fff; border:1px solid #dce6ec; border-radius:16px; padding:21px 24px 16px; box-shadow:0 7px 22px rgba(25,55,75,.055); }
.factor-line { background:#edf6f7; border-left:3px solid #168b8a; padding:11px 14px; border-radius:7px; color:#24495b; font-size:13px; margin:6px 0 12px 0; }
.caveat { color:#7a8c98; font-size:11px; margin-top:24px; padding-top:12px; border-top:1px solid #e0e8ed; }
[data-testid="stMetric"] { background:transparent; }
@media(max-width:760px) { .block-container { padding:1rem .75rem 2rem; } .hero { padding:22px; } .hero h1 { font-size:25px; } .risk-value { font-size:48px; } }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
  <div class="eyebrow">Predictive maintenance · explainable AI</div>
  <h1>Machine Failure Risk Check</h1>
  <p>Assess operating conditions and see which inputs move the model's failure-risk score.</p>
</div>
""", unsafe_allow_html=True)

with st.spinner("Preparing the model on first run. This may take a few minutes..."):
    model, background = load_model_and_background()

st.markdown('<div class="card-title">Operating conditions</div><div class="card-subtitle">Enter the current machine readings. All six inputs are required.</div>', unsafe_allow_html=True)
with st.form("prediction_form"):
    left_col, right_col = st.columns(2, gap="large")
    with left_col:
        product_type = st.selectbox("Product type", ["L", "M", "H"], help="Product quality variant.")
        process_temp = st.number_input("Process temperature (K)", min_value=280.0, max_value=330.0, value=310.0, step=0.1)
        torque = st.number_input("Torque (Nm)", min_value=0.0, max_value=150.0, value=40.0, step=0.1)
    with right_col:
        air_temp = st.number_input("Air temperature (K)", min_value=280.0, max_value=320.0, value=300.0, step=0.1)
        rpm = st.number_input("Rotational speed (rpm)", min_value=100.0, max_value=5000.0, value=1500.0, step=1.0)
        wear = st.number_input("Tool wear (min)", min_value=0.0, max_value=500.0, value=100.0, step=1.0)
    submitted = st.form_submit_button("Run risk check  →")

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
    if risk_score < 0.20:
        status_text, status_class = "LOW RISK · No failure flagged", "status-low"
    elif risk_score < 0.50:
        status_text, status_class = "MEDIUM RISK · Review conditions", "status-medium"
    else:
        status_text, status_class = "HIGH RISK · Failure risk flagged", "status-high"

    type_codes = {"L": 0, "M": 1, "H": 2}
    def predict_risk_for_shap(values):
        frame = pd.DataFrame(values, columns=RAW_FEATURES)
        frame["Type"] = frame["Type"].round().astype(int).map(
            {code: label for label, code in type_codes.items()}
        )
        return model.predict_proba(frame)[:, 1]

    shap_input = row.copy()
    shap_input["Type"] = shap_input["Type"].map(type_codes)
    explainer = shap.Explainer(predict_risk_for_shap, background, algorithm="permutation")
    explanation = explainer(shap_input.astype(float).to_numpy(), max_evals=13)
    contributions = pd.DataFrame({
        "Input feature": RAW_FEATURES,
        "SHAP contribution to risk score": explanation.values[0],
    })
    contributions["Direction"] = np.where(
        contributions["SHAP contribution to risk score"] >= 0,
        "Raises risk", "Lowers risk",
    )
    contributions = contributions.sort_values("SHAP contribution to risk score", ascending=True).reset_index(drop=True)
    top_two = contributions.reindex(
        contributions["SHAP contribution to risk score"].abs().sort_values(ascending=False).index
    ).head(2)
    factor_phrases = []
    for _, factor in top_two.iterrows():
        direction = "pushes risk up" if factor["SHAP contribution to risk score"] >= 0 else "pushes risk down"
        factor_phrases.append(f"{factor['Input feature']} {direction}")
    factor_sentence = "The strongest factors are " + " and ".join(factor_phrases) + "."

    result_left, result_right = st.columns([1, 1.7], gap="large")
    with result_left:
        st.markdown(f"""
        <div class="result-card">
          <div class="result-label">Model risk score</div>
          <div class="risk-value">{risk_score:.1%}</div>
          <div class="status-pill {status_class}">{status_text}</div>
          <div class="result-note">Model output, not a calibrated probability of failure.</div>
        </div>
        """, unsafe_allow_html=True)
    with result_right:
        st.markdown('<div class="shap-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-heading">Why this result?</div><div class="section-description">SHAP contribution to the risk score · positive values raise risk</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="factor-line">{factor_sentence}</div>', unsafe_allow_html=True)
        chart_rows = []
        chart_max = max(float(contributions["SHAP contribution to risk score"].abs().max()), 1e-9)
        axis_x, chart_width = 260, 235
        for index, factor in contributions.iterrows():
            value = float(factor["SHAP contribution to risk score"])
            bar_width = abs(value) / chart_max * chart_width
            bar_x = axis_x if value >= 0 else axis_x - bar_width
            bar_color = "#D97745" if value >= 0 else "#168B8A"
            label = str(factor["Input feature"])
            chart_rows.append(
                f'<text x="0" y="{index * 34 + 21}" class="chart-label">{label}</text>'
                f'<rect x="{bar_x:.1f}" y="{index * 34 + 7}" width="{bar_width:.1f}" height="18" rx="4" fill="{bar_color}" />'
            )
        chart_svg = (
            '<svg viewBox="0 0 510 218" role="img" aria-label="Sorted SHAP contributions, teal lowers risk and coral raises risk">'
            '<style>.chart-label{font:12px sans-serif;fill:#314e61}</style>'
            '<line x1="260" y1="2" x2="260" y2="210" stroke="#8193a0" stroke-width="1" />'
            + "".join(chart_rows)
            + '</svg>'
        )
        st.markdown(
            f'<div style="width:100%;overflow:hidden">{chart_svg}</div>',
            unsafe_allow_html=True,
        )
        st.markdown('<div class="section-description">Positive bars raise the score; negative bars lower it. SHAP explains model behavior, not causation.</div></div>', unsafe_allow_html=True)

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
st.markdown('<div class="caveat">Research demo only · Uses the synthetic UCI AI4I 2020 dataset. Not validated for real factory safety or maintenance decisions.</div>', unsafe_allow_html=True)

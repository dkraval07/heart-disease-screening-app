import os
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from fpdf import FPDF
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler

# ---------------------------------------------------------
# 0. AUTO-CREATE .streamlit/config.toml SO NO HIDDEN FOLDER
#    UPLOAD IS NEEDED IN GIT REPOSITORIES
# ---------------------------------------------------------
def ensure_streamlit_theme():
    config_dir = Path(".streamlit")
    config_file = config_dir / "config.toml"
    theme_content = """[theme]
primaryColor = "#D93848"
backgroundColor = "#F8FAFC"
secondaryBackgroundColor = "#E2E8F0"
textColor = "#0F172A"
font = "sans serif"
"""
    if not config_file.exists():
        config_dir.mkdir(parents=True, exist_ok=True)
        config_file.write_text(theme_content, encoding="utf-8")

ensure_streamlit_theme()

st.set_page_config(
    page_title="Heart Disease Clinical Risk Platform",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .stApp { background-color: #F8FAFC; color: #0F172A; }
    section[data-testid="stSidebar"] { background-color: #E2E8F0; }
    .risk-card-high {
        background-color: #FEE2E2; border-left: 6px solid #D93848;
        padding: 1rem 1.25rem; border-radius: 0.5rem; color: #7F1D1D;
    }
    .risk-card-mod {
        background-color: #FEF3C7; border-left: 6px solid #D97706;
        padding: 1rem 1.25rem; border-radius: 0.5rem; color: #78350F;
    }
    .risk-card-low {
        background-color: #DCFCE7; border-left: 6px solid #16A34A;
        padding: 1rem 1.25rem; border-radius: 0.5rem; color: #14532D;
    }
</style>
""", unsafe_allow_html=True)

DATA_FILE = "heart_patients_named.csv"

CP_LABELS = {
    0: "Typical Angina (0)",
    1: "Atypical Angina (1)",
    2: "Non-Anginal Pain (2)",
    3: "Asymptomatic (3)",
}
RESTECG_LABELS = {
    0: "Normal (0)",
    1: "ST-T Wave Abnormality (1)",
    2: "Left Ventricular Hypertrophy (2)",
}
SLOPE_LABELS = {
    0: "Upsloping (0)",
    1: "Flat (1)",
    2: "Downsloping (2)",
}
THAL_LABELS = {
    1: "Fixed Defect (1)",
    2: "Normal Blood Flow (2)",
    3: "Reversible Defect (3)",
}

def load_dataset() -> pd.DataFrame:
    if os.path.exists(DATA_FILE):
        df = pd.read_csv(DATA_FILE)
    elif os.path.exists("heart.csv"):
        df = pd.read_csv("heart.csv")
    else:
        st.error(f"Dataset '{DATA_FILE}' not found. Please place '{DATA_FILE}' in the app folder.")
        st.stop()

    rename_map = {
        "trtbps": "trestbps",
        "thalachh": "thalach",
        "exng": "exang",
        "caa": "ca",
        "thall": "thal",
        "output": "target",
    }
    df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})
    if "patient_id" not in df.columns:
        df.insert(0, "patient_id", [f"PT-{1001 + i}" for i in range(len(df))])
    if "full_name" not in df.columns:
        df.insert(1, "full_name", [f"Patient {i + 1}" for i in range(len(df))])
    return df

@st.cache_resource
def train_models(df_hash: int, df: pd.DataFrame):
    feature_cols = [
        "age", "sex", "cp", "trestbps", "chol", "fbs",
        "restecg", "thalach", "exang", "oldpeak", "slope", "ca", "thal"
    ]
    X = df[feature_cols]
    y = df["target"]

    cat_cols = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]
    num_cols = ["age", "trestbps", "chol", "thalach", "oldpeak"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", RobustScaler(), num_cols),
            ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), cat_cols),
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.30, random_state=42, stratify=y
    )

    candidates = {
        "Logistic Regression": LogisticRegression(C=0.5, class_weight="balanced", max_iter=1000, random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=5, min_samples_leaf=4, class_weight="balanced", random_state=42
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=150, learning_rate=0.05, max_depth=3, random_state=42
        ),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    trained = {}
    benchmarks = []

    for name, clf in candidates.items():
        pipe = Pipeline([("prep", preprocessor), ("model", clf)])
        cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc")
        pipe.fit(X_train, y_train)
        test_probs = pipe.predict_proba(X_test)[:, 1]
        test_auc = roc_auc_score(y_test, test_probs)
        trained[name] = {
            "pipeline": pipe,
            "cv_auc_mean": cv_scores.mean(),
            "cv_auc_std": cv_scores.std(),
            "test_auc": test_auc,
            "X_test": X_test,
            "y_test": y_test,
            "test_probs": test_probs,
        }
        benchmarks.append({
            "Model": name,
            "5-Fold CV ROC-AUC": f"{cv_scores.mean():.3f} ± {cv_scores.std():.3f}",
            "Holdout Test ROC-AUC": f"{test_auc:.3f}",
        })

    return trained, pd.DataFrame(benchmarks), feature_cols

def get_patient_contributions(pipe: Pipeline, patient_df: pd.DataFrame) -> pd.DataFrame:
    prep = pipe.named_steps["prep"]
    model = pipe.named_steps["model"]
    transformed = prep.transform(patient_df)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    X_vec = transformed[0]
    feat_names = prep.get_feature_names_out()

    if hasattr(model, "coef_"):
        raw_contrib = X_vec * model.coef_[0]
    else:
        importances = model.feature_importances_
        raw_contrib = np.where(X_vec > 0, importances, -importances * 0.5)

    pretty_labels = {
        "age": f"Age ({int(patient_df['age'].iloc[0])} yrs)",
        "sex": f"Sex ({'Male' if patient_df['sex'].iloc[0] == 1 else 'Female'})",
        "cp": f"Chest Pain: {CP_LABELS.get(int(patient_df['cp'].iloc[0]), '')}",
        "trestbps": f"Resting BP ({int(patient_df['trestbps'].iloc[0])} mmHg)",
        "chol": f"Cholesterol ({int(patient_df['chol'].iloc[0])} mg/dL)",
        "fbs": f"Fasting Blood Sugar ({'>120' if patient_df['fbs'].iloc[0] == 1 else '<=120'})",
        "restecg": f"Resting ECG ({int(patient_df['restecg'].iloc[0])})",
        "thalach": f"Max Heart Rate ({int(patient_df['thalach'].iloc[0])} bpm)",
        "exang": f"Exercise Angina ({'Yes' if patient_df['exang'].iloc[0] == 1 else 'No'})",
        "oldpeak": f"ST Depression ({patient_df['oldpeak'].iloc[0]} mm)",
        "slope": f"ST Slope ({int(patient_df['slope'].iloc[0])})",
        "ca": f"Major Vessels ({int(patient_df['ca'].iloc[0])})",
        "thal": f"Thalassemia ({int(patient_df['thal'].iloc[0])})",
    }

    grouped = {}
    for fname, val in zip(feat_names, raw_contrib):
        clean_base = fname.split("__")[1].split("_")[0]
        label = pretty_labels.get(clean_base, clean_base)
        grouped[label] = grouped.get(label, 0.0) + float(val)

    contrib_df = (
        pd.DataFrame({"Feature": list(grouped.keys()), "Impact": list(grouped.values())})
        .assign(AbsImpact=lambda d: d["Impact"].abs())
        .sort_values("AbsImpact", ascending=True)
        .tail(8)
    )
    return contrib_df

def build_patient_pdf(
    patient_info: dict,
    prob: float,
    threshold: float,
    model_name: str,
    drivers_df: pd.DataFrame,
    clinic_name: str = "CardioCare Heart & Vascular Institute",
    doctor_name: str = "Dr. A. Mehta, MD (Cardiology)",
    doctor_reg: str = "Reg. No: MCI-48291",
) -> bytes:
    pdf = FPDF()
    pdf.add_page()
    pdf.set_auto_page_break(auto=True, margin=15)

    # 1. Crimson Hospital/Clinic Header Banner
    pdf.set_fill_color(217, 56, 72)
    pdf.rect(0, 0, 210, 32, "F")
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 15)
    pdf.set_xy(12, 6)
    pdf.cell(0, 8, clinic_name.upper(), ln=True)
    pdf.set_font("Helvetica", "", 10.5)
    pdf.set_x(12)
    pdf.cell(0, 7, "CARDIOVASCULAR RISK SCREENING & DIAGNOSTIC SUMMARY REPORT", ln=True)

    # 2. Patient Metadata Header
    pdf.set_text_color(15, 23, 42)
    pdf.set_xy(12, 38)
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(95, 8, f"Patient Name: {patient_info['full_name']}")
    pdf.cell(0, 8, f"Patient ID: {patient_info['patient_id']}", ln=True)

    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(71, 85, 105)
    pdf.cell(95, 6, f"Report Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    pdf.cell(0, 6, f"Active Classifier: {model_name}", ln=True)
    pdf.ln(4)

    # 3. Color-Coded Risk Summary Banner
    if prob >= threshold:
        risk_tier = "HIGH RISK"
        pdf.set_fill_color(254, 226, 226)
        pdf.set_text_color(153, 27, 27)
    elif prob >= threshold * 0.75:
        risk_tier = "MODERATE RISK"
        pdf.set_fill_color(254, 243, 199)
        pdf.set_text_color(146, 64, 14)
    else:
        risk_tier = "LOW RISK"
        pdf.set_fill_color(220, 252, 231)
        pdf.set_text_color(22, 101, 52)

    pdf.set_font("Helvetica", "B", 11.5)
    pdf.cell(
        0,
        12,
        f"  Screening Result: {risk_tier}  |  Predicted Probability: {prob * 100:.1f}% (Threshold: {threshold * 100:.0f}%)",
        border=1,
        ln=True,
        fill=True,
    )
    pdf.ln(5)

    # 4. Two-Column Shaded Clinical Vitals Table
    pdf.set_text_color(15, 23, 42)
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 8, "1. Patient Clinical Measurements", ln=True)
    pdf.set_font("Helvetica", "", 10)

    vitals = [
        ("Age", f"{int(patient_info['age'])} years", "Sex", "Male" if patient_info["sex"] == 1 else "Female"),
        ("Chest Pain Type", CP_LABELS.get(int(patient_info["cp"]), str(patient_info["cp"])), "Resting Blood Pressure", f"{int(patient_info['trestbps'])} mmHg"),
        ("Serum Cholesterol", f"{int(patient_info['chol'])} mg/dL", "Fasting Blood Sugar > 120", "Yes" if patient_info["fbs"] == 1 else "No"),
        ("Max Heart Rate", f"{int(patient_info['thalach'])} bpm", "Exercise-Induced Angina", "Yes" if patient_info["exang"] == 1 else "No"),
        ("ST Depression (Oldpeak)", f"{patient_info['oldpeak']} mm", "ST Slope", SLOPE_LABELS.get(int(patient_info["slope"]), str(patient_info["slope"]))),
        ("Major Vessels (ca)", f"{int(patient_info['ca'])}", "Thalassemia", THAL_LABELS.get(int(patient_info["thal"]), str(patient_info["thal"]))),
    ]

    for k1, v1, k2, v2 in vitals:
        pdf.set_fill_color(241, 245, 249)
        pdf.cell(48, 7, f" {k1}", border=1, fill=True)
        pdf.cell(45, 7, f" {v1}", border=1)
        pdf.cell(50, 7, f" {k2}", border=1, fill=True)
        pdf.cell(43, 7, f" {v2}", border=1, ln=True)

    # 5. Primary Model Risk Drivers Table
    pdf.ln(5)
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 8, "2. Primary Model Risk Drivers for This Patient", ln=True)
    pdf.set_font("Helvetica", "", 10)

    for _, row in drivers_df.iloc[::-1].iterrows():
        direction = "Increases Risk (+)" if row["Impact"] >= 0 else "Protective (-)"
        pdf.cell(115, 7, f" - {row['Feature']}", border=1)
        pdf.cell(71, 7, f" {direction} ({row['Impact']:+.3f})", border=1, ln=True)

    # 6. Reviewing Physician / Doctor Signature Block
    pdf.ln(10)
    pdf.set_text_color(15, 23, 42)
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(115, 6, f"Clinic / Facility: {clinic_name}")
    pdf.cell(71, 6, "_______________________________", ln=True)
    pdf.set_font("Helvetica", "B", 10)
    pdf.cell(115, 6, f"Reviewing Physician: {doctor_name}")
    pdf.set_font("Helvetica", "", 9.5)
    pdf.cell(71, 6, "Authorized Physician Signature & Stamp", ln=True)
    if doctor_reg.strip():
        pdf.set_text_color(71, 85, 105)
        pdf.set_font("Helvetica", "", 9)
        pdf.cell(115, 5, doctor_reg, ln=True)

    # 7. Red Disclaimer Footer
    pdf.ln(6)
    pdf.set_font("Helvetica", "I", 8.5)
    pdf.set_text_color(217, 56, 72)
    pdf.multi_cell(
        0,
        4.5,
        "Disclaimer: This report is generated by a machine learning screening tool for informational purposes only and is not a clinical diagnosis. Consult a licensed cardiologist or physician.",
    )
    return bytes(pdf.output())

# ---------------------------------------------------------
# MAIN APPLICATION
# ---------------------------------------------------------
df = load_dataset()
trained_models, benchmark_df, feature_cols = train_models(len(df), df)

st.sidebar.title("❤️ Clinical Screening")
selected_model = st.sidebar.selectbox(
    "Select Classification Model",
    list(trained_models.keys()),
    index=0,
)

patient_options = [f"{r['patient_id']} — {r['full_name']}" for _, r in df.iterrows()]
selected_patient_label = st.sidebar.selectbox("Select Patient Record", patient_options, index=0)
selected_pid = selected_patient_label.split(" — ")[0]
patient_row = df[df["patient_id"] == selected_pid].iloc[0]

st.sidebar.markdown("---")
st.sidebar.subheader("Patient Clinical Vitals")

age_val = st.sidebar.slider("Age (years)", 20, 90, int(patient_row["age"]))
sex_val = st.sidebar.selectbox("Biological Sex", [1, 0], index=0 if int(patient_row["sex"]) == 1 else 1, format_func=lambda x: "Male" if x == 1 else "Female")
cp_val = st.sidebar.selectbox("Chest Pain Type", list(CP_LABELS.keys()), index=int(patient_row["cp"]), format_func=lambda x: CP_LABELS[x])
trestbps_val = st.sidebar.slider("Resting Blood Pressure (mmHg)", 80, 220, int(patient_row["trestbps"]))
chol_val = st.sidebar.slider("Serum Cholesterol (mg/dL)", 100, 600, int(patient_row["chol"]))
thalach_val = st.sidebar.slider("Max Heart Rate Achieved (bpm)", 60, 220, int(patient_row["thalach"]))
fbs_val = st.sidebar.selectbox("Fasting Blood Sugar > 120 mg/dL", [0, 1], index=int(patient_row["fbs"]), format_func=lambda x: "Yes" if x == 1 else "No")
restecg_val = st.sidebar.selectbox("Resting ECG", list(RESTECG_LABELS.keys()), index=int(patient_row["restecg"]), format_func=lambda x: RESTECG_LABELS[x])
exang_val = st.sidebar.selectbox("Exercise-Induced Angina", [0, 1], index=int(patient_row["exang"]), format_func=lambda x: "Yes" if x == 1 else "No")
oldpeak_val = st.sidebar.slider("ST Depression (Oldpeak)", 0.0, 6.5, float(patient_row["oldpeak"]), step=0.1)
slope_val = st.sidebar.selectbox("ST Slope", list(SLOPE_LABELS.keys()), index=int(patient_row["slope"]), format_func=lambda x: SLOPE_LABELS[x])
ca_val = st.sidebar.selectbox("Major Vessels Colored (0-4)", [0, 1, 2, 3, 4], index=int(patient_row["ca"]))
thal_val = st.sidebar.selectbox("Thalassemia", list(THAL_LABELS.keys()), index=[1, 2, 3].index(int(patient_row["thal"])) if int(patient_row["thal"]) in [1, 2, 3] else 1, format_func=lambda x: THAL_LABELS[x])

with st.sidebar.expander("Advanced Clinical & Report Settings"):
    threshold = st.slider("Decision Threshold (Recall Priority)", 0.20, 0.70, 0.42, 0.02)
    clinic_name_input = st.text_input("Hospital / Clinic Name", value="CardioCare Heart & Vascular Institute")
    doctor_name_input = st.text_input("Reviewing Physician Name", value="Dr. A. Mehta, MD (Cardiology)")
    doctor_reg_input = st.text_input("Physician Registration / License No.", value="Reg. No: MCI-48291")

active_input = {
    "patient_id": patient_row["patient_id"],
    "full_name": patient_row["full_name"],
    "age": age_val,
    "sex": sex_val,
    "cp": cp_val,
    "trestbps": trestbps_val,
    "chol": chol_val,
    "fbs": fbs_val,
    "restecg": restecg_val,
    "thalach": thalach_val,
    "exang": exang_val,
    "oldpeak": oldpeak_val,
    "slope": slope_val,
    "ca": ca_val,
    "thal": thal_val,
}
input_df = pd.DataFrame([{k: active_input[k] for k in feature_cols}])

active_bundle = trained_models[selected_model]
active_pipe = active_bundle["pipeline"]
pred_prob = float(active_pipe.predict_proba(input_df)[0, 1])

st.title("Heart Disease Risk Screening & Cohort Analytics")
st.caption(f"Active Patient: **{patient_row['full_name']} ({patient_row['patient_id']})** • Active Model: **{selected_model}**")

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🩺 Individual Risk & Report",
    "📊 Whole-CSV Cohort Analysis",
    "📋 Batch Scoring (All Patients)",
    "➕ Register New Patient",
    "🎯 Model Performance",
])

# ---------------------------------------------------------
# TAB 1: INDIVIDUAL PATIENT RISK & REPORT DOWNLOAD
# ---------------------------------------------------------
with tab1:
    c1, c2, c3 = st.columns([1, 2, 1])
    with c1:
        st.metric("Predicted Risk Probability", f"{pred_prob * 100:.1f}%", f"Threshold: {threshold * 100:.0f}%")
    with c2:
        if pred_prob >= threshold:
            st.markdown(
                f"<div class='risk-card-high'><strong>HIGH RISK — Clinical Follow-Up Recommended</strong><br>"
                f"Patient {patient_row['full_name']} ({patient_row['patient_id']}) exceeds the {threshold:.2f} screening threshold.</div>",
                unsafe_allow_html=True,
            )
        elif pred_prob >= threshold * 0.75:
            st.markdown(
                f"<div class='risk-card-mod'><strong>MODERATE RISK — Preventive Monitoring Suggested</strong><br>"
                f"Patient {patient_row['full_name']} is approaching the {threshold:.2f} screening threshold.</div>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"<div class='risk-card-low'><strong>LOW RISK — Routine Wellness Schedule</strong><br>"
                f"Patient {patient_row['full_name']} is below the {threshold:.2f} screening threshold.</div>",
                unsafe_allow_html=True,
            )
    with c3:
        st.metric("Model Holdout ROC-AUC", f"{active_bundle['test_auc']:.3f}", f"CV: {active_bundle['cv_auc_mean']:.3f}")

    st.markdown("###")
    col_left, col_right = st.columns(2)

    drivers_df = get_patient_contributions(active_pipe, input_df)
    with col_left:
        st.subheader("Key Risk Drivers for This Patient")
        colors = ["#D93848" if v >= 0 else "#2ECC71" for v in drivers_df["Impact"]]
        fig_drivers = go.Figure(
            go.Bar(
                x=drivers_df["Impact"],
                y=drivers_df["Feature"],
                orientation="h",
                marker_color=colors,
            )
        )
        fig_drivers.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            xaxis_title="Relative Risk Contribution",
            height=360,
            margin=dict(l=10, r=10, t=10, b=10),
        )
        st.plotly_chart(fig_drivers, use_container_width=True)

    with col_right:
        st.subheader("Patient Position vs. Entire Cohort")
        plot_df = df.copy()
        plot_df["Diagnosis"] = plot_df["target"].map({0: "No Heart Disease", 1: "Heart Disease"})
        fig_pos = px.scatter(
            plot_df,
            x="age",
            y="chol",
            color="Diagnosis",
            size="thalach",
            opacity=0.6,
            color_discrete_map={"No Heart Disease": "#2ECC71", "Heart Disease": "#D93848"},
            hover_data=["patient_id", "full_name", "trestbps"],
            labels={"age": "Age (yrs)", "chol": "Cholesterol (mg/dL)", "thalach": "Max HR"},
        )
        fig_pos.add_trace(
            go.Scatter(
                x=[age_val],
                y=[chol_val],
                mode="markers+text",
                marker=dict(size=18, color="#FACC15", symbol="star", line=dict(width=1.5, color="#0F172A")),
                text=[patient_row["patient_id"]],
                textposition="top center",
                name="Active Patient",
            )
        )
        fig_pos.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=360,
            margin=dict(l=10, r=10, t=10, b=10),
        )
        st.plotly_chart(fig_pos, use_container_width=True)

    st.markdown("---")
    st.subheader(f"Export Individual Report for {patient_row['full_name']} ({patient_row['patient_id']})")
    safe_name = f"{patient_row['patient_id']}_{patient_row['full_name'].replace(' ', '_')}"

    dl1, dl2 = st.columns(2)
    with dl1:
        pdf_bytes = build_patient_pdf(
            active_input,
            pred_prob,
            threshold,
            selected_model,
            drivers_df,
            clinic_name=clinic_name_input,
            doctor_name=doctor_name_input,
            doctor_reg=doctor_reg_input,
        )
        st.download_button(
            label="📄 Download Single-Patient PDF Clinical Report",
            data=pdf_bytes,
            file_name=f"{safe_name}_Report.pdf",
            mime="application/pdf",
            use_container_width=True,
        )
    with dl2:
        record_out = active_input.copy()
        record_out["clinic_name"] = clinic_name_input
        record_out["reviewing_physician"] = doctor_name_input
        record_out["model_used"] = selected_model
        record_out["predicted_risk_probability"] = round(pred_prob, 4)
        record_out["risk_classification"] = "High Risk" if pred_prob >= threshold else "Low/Moderate Risk"
        csv_bytes = pd.DataFrame([record_out]).to_csv(index=False).encode("utf-8")
        st.download_button(
            label="📊 Download Single-Patient CSV Record",
            data=csv_bytes,
            file_name=f"{safe_name}_Record.csv",
            mime="text/csv",
            use_container_width=True,
        )

# ---------------------------------------------------------
# TAB 2: WHOLE-CSV COHORT ANALYSIS (ORIGINAL EDA PRESERVED)
# ---------------------------------------------------------
with tab2:
    st.subheader(f"Full Dataset Exploratory Analysis ({len(df)} Patients — Outliers Preserved)")
    eda_df = df.copy()
    eda_df["Diagnosis"] = eda_df["target"].map({0: "No Heart Disease", 1: "Heart Disease"})
    eda_df["Chest Pain"] = eda_df["cp"].map(CP_LABELS)

    r1c1, r1c2 = st.columns(2)
    with r1c1:
        fig_bubble = px.scatter(
            eda_df,
            x="age",
            y="chol",
            color="Diagnosis",
            size="thalach",
            opacity=0.65,
            color_discrete_map={"No Heart Disease": "#2ECC71", "Heart Disease": "#D93848"},
            hover_data=["patient_id", "full_name", "trestbps"],
            title="Age vs. Cholesterol (Bubble Size = Max Heart Rate)",
        )
        fig_bubble.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_bubble, use_container_width=True)

    with r1c2:
        fig_hist = px.histogram(
            eda_df,
            x="chol",
            color="Diagnosis",
            marginal="box",
            nbins=28,
            barmode="overlay",
            opacity=0.7,
            color_discrete_map={"No Heart Disease": "#2ECC71", "Heart Disease": "#D93848"},
            title="Cholesterol Distribution & Boxplot (Clinical Outliers Retained)",
        )
        fig_hist.add_vline(x=200, line_dash="dash", line_color="#D97706", annotation_text="Borderline (200)")
        fig_hist.add_vline(x=240, line_dash="dash", line_color="#D93848", annotation_text="High Risk (240)")
        fig_hist.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_hist, use_container_width=True)

    r2c1, r2c2 = st.columns(2)
    with r2c1:
        fig_cp = px.histogram(
            eda_df,
            x="Chest Pain",
            color="Diagnosis",
            barmode="group",
            color_discrete_map={"No Heart Disease": "#2ECC71", "Heart Disease": "#D93848"},
            title="Heart Disease Prevalence by Chest Pain Type",
        )
        fig_cp.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_cp, use_container_width=True)

    with r2c2:
        corr = df[feature_cols + ["target"]].corr().round(2)
        fig_corr = px.imshow(
            corr,
            text_auto=True,
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            title="Feature Correlation Matrix",
        )
        fig_corr.update_layout(paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_corr, use_container_width=True)

    with st.expander("View Complete Patient Dataset Table"):
        st.dataframe(df, use_container_width=True)

# ---------------------------------------------------------
# TAB 3: BATCH SCORING FOR ALL PATIENTS
# ---------------------------------------------------------
with tab3:
    st.subheader(f"Batch Risk Screening Across All {len(df)} Patients ({selected_model})")
    all_probs = active_pipe.predict_proba(df[feature_cols])[:, 1]
    batch_df = df[["patient_id", "full_name", "age", "sex", "cp", "trestbps", "chol", "thalach", "target"]].copy()
    batch_df["risk_probability"] = np.round(all_probs, 4)
    batch_df["risk_percent"] = (all_probs * 100).round(1)
    batch_df["risk_tier"] = np.where(
        all_probs >= threshold,
        "High Risk",
        np.where(all_probs >= threshold * 0.75, "Moderate Risk", "Low Risk"),
    )

    filter_tier = st.multiselect(
        "Filter by Risk Tier",
        ["High Risk", "Moderate Risk", "Low Risk"],
        default=["High Risk", "Moderate Risk", "Low Risk"],
    )
    filtered_batch = batch_df[batch_df["risk_tier"].isin(filter_tier)].sort_values("risk_probability", ascending=False)

    st.dataframe(filtered_batch, use_container_width=True)
    batch_csv = filtered_batch.to_csv(index=False).encode("utf-8")
    st.download_button(
        label=f"⬇️ Download All Scored Patients CSV ({len(filtered_batch)} rows)",
        data=batch_csv,
        file_name=f"All_Patients_Risk_Predictions_{selected_model.replace(' ', '_')}.csv",
        mime="text/csv",
    )

# ---------------------------------------------------------
# TAB 4: REGISTER NEW PATIENT DIRECTLY INTO CSV
# ---------------------------------------------------------
with tab4:
    st.subheader("Register a New Patient Record")
    existing_nums = [
        int(pid.split("-")[1]) for pid in df["patient_id"] if "-" in str(pid) and str(pid).split("-")[1].isdigit()
    ]
    next_id = f"PT-{(max(existing_nums) + 1) if existing_nums else 1001}"
    st.info(f"Next Assigned Patient ID: **{next_id}** (automatically saved to `{DATA_FILE}`)")

    with st.form("register_patient_form", clear_on_submit=True):
        f1, f2, f3 = st.columns(3)
        with f1:
            new_name = st.text_input("Full Name *", placeholder="e.g., Meera Kulkarni")
            new_age = st.number_input("Age (years)", 20, 100, 52)
            new_sex = st.selectbox("Sex", [1, 0], format_func=lambda x: "Male" if x == 1 else "Female")
            new_cp = st.selectbox("Chest Pain Type", list(CP_LABELS.keys()), format_func=lambda x: CP_LABELS[x])
            new_target = st.selectbox("Confirmed Clinical Outcome (Target)", [0, 1], format_func=lambda x: "0 — No Heart Disease" if x == 0 else "1 — Heart Disease Confirmed")
        with f2:
            new_trestbps = st.number_input("Resting Blood Pressure (mmHg)", 80, 220, 130)
            new_chol = st.number_input("Cholesterol (mg/dL)", 100, 600, 235)
            new_fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dL", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
            new_restecg = st.selectbox("Resting ECG", list(RESTECG_LABELS.keys()), format_func=lambda x: RESTECG_LABELS[x])
        with f3:
            new_thalach = st.number_input("Max Heart Rate (bpm)", 60, 220, 152)
            new_exang = st.selectbox("Exercise-Induced Angina", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
            new_oldpeak = st.number_input("ST Depression (Oldpeak)", 0.0, 6.5, 1.0, step=0.1)
            new_slope = st.selectbox("ST Slope", list(SLOPE_LABELS.keys()), format_func=lambda x: SLOPE_LABELS[x])
            new_ca = st.selectbox("Major Vessels (0-4)", [0, 1, 2, 3, 4])
            new_thal = st.selectbox("Thalassemia", [1, 2, 3], index=1, format_func=lambda x: THAL_LABELS[x])

        submitted = st.form_submit_button("Save Patient & Update Dataset")
        if submitted:
            if not new_name.strip():
                st.error("Please enter the patient's full name.")
            else:
                new_row = pd.DataFrame([{
                    "patient_id": next_id,
                    "full_name": new_name.strip(),
                    "age": int(new_age),
                    "sex": int(new_sex),
                    "cp": int(new_cp),
                    "trestbps": int(new_trestbps),
                    "chol": int(new_chol),
                    "fbs": int(new_fbs),
                    "restecg": int(new_restecg),
                    "thalach": int(new_thalach),
                    "exang": int(new_exang),
                    "oldpeak": float(new_oldpeak),
                    "slope": int(new_slope),
                    "ca": int(new_ca),
                    "thal": int(new_thal),
                    "target": int(new_target),
                }])
                updated_df = pd.concat([df, new_row], ignore_index=True)
                updated_df.to_csv(DATA_FILE, index=False)
                st.cache_resource.clear()
                st.success(f"Registered **{new_name.strip()} ({next_id})** and updated `{DATA_FILE}`!")
                st.rerun()

# ---------------------------------------------------------
# TAB 5: MODEL PERFORMANCE & BENCHMARKING
# ---------------------------------------------------------
with tab5:
    st.subheader("Cross-Validation & Holdout Benchmark Comparison")
    st.dataframe(benchmark_df, use_container_width=True)

    y_test = active_bundle["y_test"]
    test_probs = active_bundle["test_probs"]
    y_pred = (test_probs >= threshold).astype(int)

    m1, m2 = st.columns(2)
    with m1:
        st.markdown(f"**Confusion Matrix — {selected_model} (Threshold = {threshold:.2f})**")
        cm = confusion_matrix(y_test, y_pred)
        fig_cm = px.imshow(
            cm,
            text_auto=True,
            x=["Predicted Negative", "Predicted Positive"],
            y=["Actual Negative", "Actual Positive"],
            color_continuous_scale="Reds",
        )
        fig_cm.update_layout(paper_bgcolor="rgba(0,0,0,0)", height=350)
        st.plotly_chart(fig_cm, use_container_width=True)

    with m2:
        st.markdown(f"**Classification Report — {selected_model}**")
        report_dict = classification_report(y_test, y_pred, output_dict=True)
        report_df = pd.DataFrame(report_dict).transpose().round(3)
        st.dataframe(report_df, use_container_width=True)

import os
from datetime import datetime
import matplotlib.pyplot as plt
import pandas as pd
import shap
import streamlit as st
import xgboost as xgb

FEATURES = [
    "chamber_pressure_bar",
    "lox_inlet_temp_k",
    "fuel_flow_rate_kgs",
    "turbopump_vib_mms",
    "valve_position_pct",
]
LOG_FILE = "hitl_audit_log.csv"

st.set_page_config(page_title="EAI_ISRO | HITL Propulsion Monitor", layout="wide")
st.title("EAI_ISRO: Explainable AI & Human-in-the-Loop Propulsion Monitor")


@st.cache_resource
def load_artifacts():
    model = xgb.XGBClassifier()
    model.load_model("eai_isro_xgb.json")
    explainer = shap.TreeExplainer(model)
    test_df = pd.read_csv("test_telemetry.csv")
    return model, explainer, test_df


model, explainer, test_df = load_artifacts()

# --- Sidebar: Replay vs. Manual Fault Injection ---
st.sidebar.header("Telemetry Input Mode")
mode = st.sidebar.radio("Select Source", ["Replay Test Dataset", "Manual Fault Injection"])

if mode == "Replay Test Dataset":
    row_idx = st.sidebar.slider("Select Telemetry Sample Index", 0, len(test_df) - 1, 0)
    sample = test_df.loc[[row_idx], FEATURES]
    ground_truth = test_df.loc[row_idx, "fault_type"]
    st.sidebar.info(f"Simulated Ground Truth: **{ground_truth}**")
else:
    st.sidebar.caption("Adjust sliders to simulate abnormal propulsion states:")
    sample = pd.DataFrame([{
        "chamber_pressure_bar": st.sidebar.slider("Chamber Pressure (bar)", 35.0, 60.0, 52.0, 0.1),
        "lox_inlet_temp_k": st.sidebar.slider("LOX Inlet Temp (K)", 85.0, 110.0, 90.5, 0.1),
        "fuel_flow_rate_kgs": st.sidebar.slider("Fuel Flow Rate (kg/s)", 30.0, 50.0, 42.0, 0.1),
        "turbopump_vib_mms": st.sidebar.slider("Turbopump Vibration (mm/s)", 0.5, 12.0, 2.2, 0.1),
        "valve_position_pct": st.sidebar.slider("Valve Position (%)", 60.0, 100.0, 100.0, 0.5),
    }])
    ground_truth = "Manual Simulation"

# --- AI Inference & SHAP Explanation ---
prob_abnormal = float(model.predict_proba(sample)[0][1])
is_abnormal = prob_abnormal >= 0.5
shap_values = explainer(sample)

# --- Top Metrics Row ---
col1, col2, col3 = st.columns(3)
col1.metric("AI Status", "ABNORMAL" if is_abnormal else "NOMINAL")
col2.metric("Anomaly Confidence", f"{prob_abnormal * 100:.1f}%")
col3.metric(
    "AI Recommendation",
    "THROTTLE-DOWN / ABORT" if is_abnormal else "CONTINUE TEST",
)

st.divider()

# --- Main Split: Sensor Snapshot + SHAP Explanation ---
left, right = st.columns([1, 1.3])

with left:
    st.subheader("Live Sensor Snapshot")
    st.dataframe(sample.T.rename(columns={sample.index[0]: "Current Value"}), use_container_width=True)

    st.subheader("Human-in-the-Loop (HITL) Decision")
    operator_note = st.text_input("Operator Note (optional)", placeholder="e.g., Confirmed cavitation spike")
    b1, b2, b3 = st.columns(3)
    decision = None
    if b1.button("Approve AI", type="primary", use_container_width=True):
        decision = "APPROVED"
    if b2.button("Override (Continue)", use_container_width=True):
        decision = "OVERRIDDEN"
    if b3.button("Escalate to Lead", use_container_width=True):
        decision = "ESCALATED"

    if decision:
        log_entry = pd.DataFrame([{
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "mode": mode,
            "ground_truth": ground_truth,
            "ai_anomaly_prob": round(prob_abnormal, 4),
            "human_decision": decision,
            "operator_note": operator_note,
        }])
        log_entry.to_csv(LOG_FILE, mode="a", header=not os.path.exists(LOG_FILE), index=False)
        st.success(f"Logged operator decision: **{decision}**")

with right:
    st.subheader("Explainable AI (SHAP Feature Attribution)")
    fig, ax = plt.subplots(figsize=(7, 4))
    shap.plots.waterfall(shap_values[0], show=False)
    st.pyplot(fig, clear_figure=True)

# --- Audit Log Viewer ---
if os.path.exists(LOG_FILE):
    st.divider()
    st.subheader("HITL Operator Audit Log")
    st.dataframe(pd.read_csv(LOG_FILE).tail(10), use_container_width=True)

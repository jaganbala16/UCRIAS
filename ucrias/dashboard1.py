# dashboard.py
import streamlit as st
import pandas as pd
import json
from pathlib import Path
from memory.memory_db import MemoryDB

OUTPUT_DIR = Path("./ucrias_outputs")
MEM_DB = MemoryDB("./ucrias_outputs/memory.db")

st.set_page_config(page_title="UCRIAS Dashboard", layout="wide")

# -------------------------------------------------------------
# Helper Functions
# -------------------------------------------------------------

def load_agg_data():
    path = OUTPUT_DIR / "synthetic_sensors.csv"
    if path.exists():
        return pd.read_csv(path)
    return None

def load_zone_plot(zone_id):
    plot_path = OUTPUT_DIR / f"zone_{zone_id}_plot.png"
    if plot_path.exists():
        return str(plot_path)
    return None

def load_latest_model_memory():
    records = MEM_DB.read_longterm()
    model_entries = [r for r in records if r["key"].startswith("zone_model_")]
    return model_entries

def load_latest_risk_memory():
    records = MEM_DB.read_longterm()
    risk_entries = [r for r in records if r["key"].startswith("risk_")]
    return risk_entries

def load_latest_recommendations():
    records = MEM_DB.read_longterm()
    rec_entries = [r for r in records if r["key"].startswith("rec_")]
    return rec_entries

def load_session_logs():
    return MEM_DB.read_sessions()

# -------------------------------------------------------------
# UI Layout
# -------------------------------------------------------------

st.title("🌤️ UCRIAS – Urban Climate Risk Intelligence & Advisory System")
st.write("AI-enabled multi-agent analytics for temperature forecasting, risk evaluation & recommendations.")

st.divider()

# -------------------------------------------------------------
# SECTION 1 — Sensor Data
# -------------------------------------------------------------
st.header("📡 Sensor Data")

df = load_agg_data()
if df is None:
    st.warning("No sensor data found. Run the pipeline first.")
else:
    st.success("Sensor dataset loaded.")
    st.dataframe(df.head(20), use_container_width=True)

st.divider()

# -------------------------------------------------------------
# SECTION 2 — Model Outputs
# -------------------------------------------------------------
st.header("🤖 Model Training Summary")

model_logs = load_latest_model_memory()
if not model_logs:
    st.info("No model logs found yet.")
else:
    for entry in model_logs:
        st.subheader(f"Model for {entry['key']}")
        st.json(entry["value"])

st.divider()

# -------------------------------------------------------------
# SECTION 3 — Risk Assessment
# -------------------------------------------------------------
st.header("🔥 Heat Risk Assessment (Latest)")

risk_logs = load_latest_risk_memory()
if not risk_logs:
    st.info("No risk assessment logs yet.")
else:
    for entry in risk_logs:
        zone = entry["key"].replace("risk_", "")
        level = entry["value"]["level"]
        score = entry["value"]["risk_score"]
        color = "red" if level == "HIGH" else ("orange" if level == "MEDIUM" else "green")

        with st.container():
            st.markdown(f"### Zone **{zone}**")
            st.markdown(f"**Risk Level:** <span style='color:{color}; font-weight:bold;'>{level}</span>", unsafe_allow_html=True)
            st.markdown(f"**Risk Score:** {score:.2f}")

            plot_path = load_zone_plot(zone)
            if plot_path:
                st.image(plot_path, caption=f"Temperature trends for zone {zone}")

st.divider()

# -------------------------------------------------------------
# SECTION 4 — Recommendations
# -------------------------------------------------------------
st.header("📝 Recommendations")

rec_logs = load_latest_recommendations()
if not rec_logs:
    st.info("No recommendations yet.")
else:
    for entry in rec_logs:
        zone = entry["key"].replace("rec_", "")
        st.subheader(f"Zone {zone} Recommendations")
        suggestions = entry["value"]["suggestions"]

        for s in suggestions:
            st.markdown(f"- {s}")

st.divider()

# -------------------------------------------------------------
# SECTION 5 — Session Logs
# -------------------------------------------------------------
st.header("🗄️ Session Logs (Multi-Agent Interactions)")

session_logs = load_session_logs()
if not session_logs:
    st.info("No session logs found.")
else:
    for s in session_logs:
        st.subheader(f"Session: {s['session_id']}")
        st.json(s["content"])

st.divider()
st.caption("UCRIAS Dashboard — Powered by Multi-Agent AI & Urban Analytics")

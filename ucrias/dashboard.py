# dashboard.py
"""
UCRIAS Dashboard — Full-featured (Option A)
Run:
    pip install streamlit pandas plotly scikit-learn matplotlib networkx wordcloud streamlit-autorefresh requests
    streamlit run dashboard.py
Notes:
 - Place this file at your project root (same folder as ./ucrias_outputs/ and ucrias_main.py).
 - Gemini LLM calls require a valid GEMINI_API_KEY set as env var or pasted in the sidebar.
"""
from pathlib import Path
import os
import json
import sqlite3
from datetime import datetime
from collections import Counter, defaultdict
import time
import threading
import tempfile
import base64

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import matplotlib.pyplot as plt

# optional imports (graceful fallback)
try:
    from sklearn.ensemble import IsolationForest
    from sklearn.metrics import mean_squared_error
    SKLEARN_AVAILABLE = True
except Exception:
    SKLEARN_AVAILABLE = False

try:
    import networkx as nx
    NETWORKX_AVAILABLE = True
except Exception:
    NETWORKX_AVAILABLE = False

try:
    from wordcloud import WordCloud
    WORDCLOUD_AVAILABLE = True
except Exception:
    WORDCLOUD_AVAILABLE = False

try:
    from streamlit_autorefresh import st_autorefresh
    AUTOREFRESH_AVAILABLE = True
except Exception:
    AUTOREFRESH_AVAILABLE = False

# Attempt embeddings library for semantic search
try:
    from sentence_transformers import SentenceTransformer
    SENTEVAL_AVAILABLE = True
    SBERT_MODEL = SentenceTransformer('all-MiniLM-L6-v2')
except Exception:
    SENTEVAL_AVAILABLE = False
    SBERT_MODEL = None

import requests
import subprocess

# ---------- CONFIG ----------
# auto-detect outputs path: prefer Kaggle path if present
if Path("/kaggle/working/ucrias_outputs").exists():
    OUTPUT_DIR = Path("/kaggle/working/ucrias_outputs")
else:
    OUTPUT_DIR = Path("./ucrias_outputs")

TRACES_FILE = OUTPUT_DIR / "traces_metrics.json"
MEMORY_DB = OUTPUT_DIR / "memory.db"
SENSOR_CSV = OUTPUT_DIR / "synthetic_sensors.csv"
IMG_DIR = OUTPUT_DIR
UCRIAS_MAIN = Path("./ucrias_main.py")  # used for "run pipeline" button if present

st.set_page_config(page_title="UCRIAS Dashboard", layout="wide", initial_sidebar_state="expanded")

# ---------- Helpers ----------
def readable_time(ts):
    if ts is None:
        return ""
    if isinstance(ts, str):
        try:
            return datetime.fromisoformat(ts.replace("Z","")).strftime("%Y-%m-%d %H:%M:%S")
        except Exception:
            return ts
    return str(ts)

@st.cache_data
def load_traces_file(path):
    if not path.exists():
        return {"traces": [], "metrics": {}}
    try:
        with open(path, "r") as f:
            j = json.load(f)
            return j
    except Exception:
        return {"traces": [], "metrics": {}}

def traces_to_df(traces_list):
    rows = []
    for t in traces_list:
        time = t.get("time") or t.get("timestamp")
        try:
            ts = datetime.fromisoformat(time.replace("Z","")) if time else None
        except Exception:
            ts = None
        payload = t.get("payload", {}) or {}
        rows.append({
            "time": ts,
            "agent": t.get("agent") or t.get("agent_name") or payload.get("agent") or "unknown",
            "message": t.get("message", ""),
            "payload": payload
        })
    df = pd.DataFrame(rows)
    return df

def load_memory_db(path):
    if not Path(path).exists():
        return []
    conn = sqlite3.connect(str(path))
    c = conn.cursor()
    try:
        c.execute("SELECT agent, key, value, created FROM longterm")
        rows = c.fetchall()
    except Exception:
        rows = []
    conn.close()
    out = []
    for r in rows:
        try:
            val = json.loads(r[2])
        except Exception:
            val = r[2]
        out.append({"agent": r[0], "key": r[1], "value": val, "created": r[3] if len(r)>3 else None})
    return out

@st.cache_data
def load_sensor_csv(path):
    p = Path(path)
    if not p.exists():
        return None
    try:
        df = pd.read_csv(p, parse_dates=["timestamp"])
        return df
    except Exception:
        return None

def safe_display_df(df, max_rows=200):
    if df is None or df.empty:
        st.write("No data")
    else:
        st.dataframe(df.head(max_rows))

def download_button(data, filename, mime):
    b64 = base64.b64encode(data.encode()).decode()
    href = f'<a href="data:{mime};base64,{b64}" download="{filename}">Download {filename}</a>'
    st.markdown(href, unsafe_allow_html=True)

# ---------- LLM (Gemini) wrapper ----------
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-1.5")

def call_gemini(prompt: str, max_tokens=256) -> str:
    """
    Best-effort wrapper: try google.generativeai client, otherwise REST.
    Returns string message or error placeholder.
    """
    if not GEMINI_API_KEY:
        return "[No GEMINI_API_KEY set — paste your key in sidebar to enable LLM features.]"
    # try client
    try:
        import google.generativeai as genai
        genai.configure(api_key=GEMINI_API_KEY)
        resp = genai.generate_text(model=GEMINI_MODEL, prompt=prompt)
        # resp may have .text or dict
        if hasattr(resp, "text"):
            return resp.text
        return str(resp)
    except Exception:
        pass
    # try REST (simple)
    try:
        endpoint = f"https://generativelanguage.googleapis.com/v1beta2/models/{GEMINI_MODEL}:generate"
        headers = {"Authorization": f"Bearer {GEMINI_API_KEY}", "Content-Type": "application/json"}
        body = {"prompt": {"text": prompt}, "maxOutputTokens": max_tokens}
        r = requests.post(endpoint, headers=headers, json=body, timeout=15)
        if r.status_code == 200:
            jr = r.json()
            if "candidates" in jr and len(jr["candidates"])>0:
                return jr["candidates"][0].get("output", jr["candidates"][0].get("content",""))
            return json.dumps(jr)
        return f"[Gemini REST failed: {r.status_code} {r.text}]"
    except Exception as e:
        return f"[Gemini call error: {e}]"

# ---------- Load trace & memory on startup ----------
trace_bundle = load_traces_file(TRACES_FILE)
traces = trace_bundle.get("traces", []) if isinstance(trace_bundle, dict) else []
metrics = trace_bundle.get("metrics", {}) if isinstance(trace_bundle, dict) else {}
traces_df = traces_to_df(traces) if traces else pd.DataFrame()
memory_items = load_memory_db(MEMORY_DB)

# ---------- Sidebar ----------
st.sidebar.title("UCRIAS Dashboard")
page = st.sidebar.radio("Page", ["Home", "Traces Explorer", "Metrics", "Memory Viewer", "Climate Insights", "Advanced Analytics", "Run Pipeline"])
st.sidebar.markdown("---")

# auto-refresh
st.sidebar.subheader("Auto-refresh")
if AUTOREFRESH_AVAILABLE:
    interval = st.sidebar.number_input("Refresh interval (sec)", 5, 3600, 30)
    st_autorefresh(interval=interval*1000, key="autorefresh")
else:
    st.sidebar.write("Install `streamlit-autorefresh` for auto-refresh.")
    if st.sidebar.button("Manual refresh"):
        st.experimental_rerun()

# LLM controls
st.sidebar.markdown("---")
st.sidebar.subheader("LLM (Gemini)")
use_llm = st.sidebar.checkbox("Enable LLM", value=False)
if use_llm:
    key = st.sidebar.text_input("GEMINI_API_KEY (or set env)", value=GEMINI_API_KEY or "")
    model_choice = st.sidebar.text_input("Model", value=GEMINI_MODEL)
    if key:
        os.environ["GEMINI_API_KEY"] = key
        GEMINI_API_KEY = key
    if model_choice:
        os.environ["GEMINI_MODEL"] = model_choice
        GEMINI_MODEL = model_choice

st.sidebar.markdown("---")
st.sidebar.write("Outputs dir:")
st.sidebar.code(str(OUTPUT_DIR))
st.sidebar.markdown("---")
st.sidebar.write("Quick actions")
if st.sidebar.button("Open outputs folder (explorer)"):
    st.sidebar.info("Open manually in file explorer. (Not automated for security.)")

# ---------- HOME ----------
if page == "Home":
    st.title("UCRIAS — Urban Climate Risk Intelligence")
    st.markdown(
        """
        Multi-agent system visualization & monitoring.
        - Traces, metrics, memory, predictions, risk and recommendations.
        - Use **Advanced Analytics** for heatmaps, Sankey and anomaly detection.
        """
    )
    c1, c2, c3 = st.columns(3)
    c1.metric("Total traces", len(traces))
    c2.metric("Memory entries", len(memory_items))
    c3.metric("Recorded metrics", len(metrics))
    st.markdown("### Latest traces (most recent 50)")
    if traces_df.empty:
        st.info("No traces found. Run the pipeline to generate traces.")
    else:
        st.dataframe(traces_df.sort_values("time", ascending=False).head(50))
    st.markdown("### Quick visuals")
    if not traces_df.empty:
        agent_counts = traces_df["agent"].value_counts().reset_index()
        agent_counts.columns = ["agent", "count"]
        fig = px.bar(agent_counts, x="agent", y="count", title="Agent activity")
        st.plotly_chart(fig, use_container_width=True)
    st.markdown("---")
    st.caption("Tip: Use the lateral menu to explore advanced analytics and run pipeline.")

# ---------- TRACES EXPLORER ----------
if page == "Traces Explorer":
    st.title("Traces Explorer")
    if traces_df.empty:
        st.info("No traces to explore.")
    else:
        st.markdown("#### Events per hour")
        timeline = traces_df.dropna(subset=["time"]).copy()
        if not timeline.empty:
            timeline["hour"] = timeline["time"].dt.floor("H")
            eph = timeline.groupby("hour").size().reset_index(name="events")
            fig = px.line(eph, x="hour", y="events", title="Events per hour")
            st.plotly_chart(fig, use_container_width=True)
        st.markdown("#### Agent Message Stream")
        agents_list = sorted(traces_df["agent"].dropna().unique().tolist())
        sel = st.multiselect("Filter agents", agents_list, default=agents_list)
        fs = traces_df[traces_df["agent"].isin(sel)]
        if not fs.empty:
            scatter = px.scatter(fs, x="time", y="agent", hover_data=["message"], title="Message timeline")
            st.plotly_chart(scatter, use_container_width=True)
        st.markdown("#### Payload keys frequency")
        key_counter = Counter()
        for p in fs["payload"].dropna():
            if isinstance(p, dict):
                key_counter.update(p.keys())
        if key_counter:
            kdf = pd.DataFrame(key_counter.items(), columns=["key", "count"]).sort_values("count", ascending=False)
            st.table(kdf)
        else:
            st.write("No structured payload keys found.")
        # Sankey / Agent Interaction Graph
        st.markdown("#### Agent→Agent Flow (Sankey)")
        # Build rudimentary flows by scanning messages for 'reply_to' in payload/message
        flows = Counter()
        for t in traces:
            agent = t.get("agent")
            payload = t.get("payload", {}) or {}
            # check payload for reply_to, receiver, target, to
            for key in ("reply_to", "receiver", "to", "target"):
                if key in payload:
                    flows[(agent, payload[key])] += 1
        if flows and NETWORKX_AVAILABLE:
            nodes = {}
            for (a,b),cnt in flows.items():
                if a not in nodes: nodes[a]=len(nodes)
                if b not in nodes: nodes[b]=len(nodes)
            source = [nodes[a] for (a,b) in flows.keys()]
            target = [nodes[b] for (a,b) in flows.keys()]
            value = [c for c in flows.values()]
            labels = [k for k in sorted(nodes, key=lambda x: nodes[x])]
            sankey = go.Figure(go.Sankey(node=dict(label=labels), link=dict(source=source, target=target, value=value)))
            st.plotly_chart(sankey, use_container_width=True)
        elif flows:
            # fallback simple table
            ff = pd.DataFrame([{"from":a,"to":b,"count":c} for (a,b),c in flows.items()])
            st.table(ff.sort_values("count", ascending=False).head(50))
        else:
            st.write("No explicit flows found in traces to build Sankey.")

# ---------- METRICS ----------
if page == "Metrics":
    st.title("Metrics & Observability")
    st.markdown("### Metrics extracted from traces file")
    if not metrics:
        st.info("No metrics recorded in traces file.")
    else:
        mdf = pd.DataFrame(list(metrics.items()), columns=["metric", "value"])
        st.dataframe(mdf)
    # latency
    st.markdown("### Latency distribution (from payload.latency if present)")
    lat = []
    for p in traces_df["payload"].dropna():
        if isinstance(p, dict) and "latency" in p:
            try:
                lat.append(float(p["latency"]))
            except Exception:
                pass
    if lat:
        ldf = pd.DataFrame({"latency": lat})
        fig = px.histogram(ldf, x="latency", nbins=40, title="Latency distribution")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.write("No latency values found in payloads.")
    st.markdown("### Tool usage frequency")
    tool_cnt = Counter()
    for p in traces_df["payload"].dropna():
        if isinstance(p, dict) and "tool" in p:
            tool_cnt[p["tool"]] += 1
    if tool_cnt:
        tdf = pd.DataFrame(tool_cnt.items(), columns=["tool", "count"]).sort_values("count", ascending=False)
        fig = px.bar(tdf, x="tool", y="count", title="Tool usage")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.write("No tool usage metadata found.")

# ---------- MEMORY VIEWER ----------
if page == "Memory Viewer":
    st.title("Long-term Memory Viewer")
    if not memory_items:
        st.info("No long-term memory entries found. Run pipeline to populate memory.")
    else:
        mem_df = pd.DataFrame(memory_items)
        st.dataframe(mem_df)
        sel_agent = st.selectbox("Filter agent", options=["All"] + sorted(mem_df["agent"].unique().tolist()))
        if sel_agent != "All":
            st.dataframe(mem_df[mem_df["agent"]==sel_agent])
        # Memory timeline
        st.markdown("### Memory timeline")
        mem_df2 = mem_df.copy()
        mem_df2["created_dt"] = pd.to_datetime(mem_df2["created"], errors="coerce")
        if not mem_df2["created_dt"].isna().all():
            mt = mem_df2.groupby([mem_df2["created_dt"].dt.date]).size().reset_index(name="count")
            fig = px.bar(mt, x="created_dt", y="count", title="Memory entries per day")
            st.plotly_chart(fig, use_container_width=True)
        # semantic search (optional)
        st.markdown("### Semantic search (optional)")
        if SENTEVAL_AVAILABLE:
            corpus = [json.dumps(v["value"]) if isinstance(v["value"], (dict,list)) else str(v["value"]) for v in memory_items]
            embeddings = SBERT_MODEL.encode(corpus, show_progress_bar=False)
            query = st.text_input("Search memory semantically")
            if query:
                q_emb = SBERT_MODEL.encode([query])[0]
                sims = np.dot(embeddings, q_emb) / (np.linalg.norm(embeddings, axis=1) * np.linalg.norm(q_emb) + 1e-8)
                top_idx = sims.argsort()[::-1][:5]
                for i in top_idx:
                    st.write(memory_items[i])
        else:
            st.write("Install `sentence-transformers` to enable semantic search.")

# ---------- CLIMATE INSIGHTS ----------
if page == "Climate Insights":
    st.title("Climate Insights & Visuals")
    df = load_sensor_csv(SENSOR_CSV)
    if df is None:
        st.warning("Sensor CSV not found. Run pipeline to generate synthetic_sensors.csv.")
    else:
        st.subheader("Sensor sample")
        st.dataframe(df.head())
        # aggregate to zones if needed
        # attempt to find agg file or compute quickly
        st.subheader("Hourly average temperature")
        df["hour"] = df["timestamp"].dt.hour
        hourly = df.groupby("hour")["temperature"].mean().reset_index()
        fig = px.line(hourly, x="hour", y="temperature", title="Avg hourly temperature")
        st.plotly_chart(fig, use_container_width=True)
        # grid heatmap (approximate)
        st.subheader("Zone heatmap (grid)")
        # create grid by binning lat/lon into small grid
        try:
            lat_bins = np.linspace(df["lat"].min(), df["lat"].max(), 5)
            lon_bins = np.linspace(df["lon"].min(), df["lon"].max(), 5)
            df["lat_bin"] = pd.cut(df["lat"], lat_bins, labels=False, include_lowest=True)
            df["lon_bin"] = pd.cut(df["lon"], lon_bins, labels=False, include_lowest=True)
            zone_avg = df.groupby(["lat_bin","lon_bin"])["temperature"].mean().reset_index()
            pivot = zone_avg.pivot(index="lat_bin", columns="lon_bin", values="temperature")
            fig = px.imshow(pivot.values, labels=dict(x="lon_bin", y="lat_bin", color="temp"), title="Temperature heatmap (grid)")
            st.plotly_chart(fig, use_container_width=True)
        except Exception as e:
            st.write("Cannot build heatmap:", e)
        # multi-zone comparison: show top N zones if agg exists as PNGs
        st.subheader("Zone prediction visualizations")
        pngs = [f for f in os.listdir(IMG_DIR) if f.endswith(".png") and f.startswith("zone_")]
        if pngs:
            sel = st.selectbox("Select zone plot", options=pngs)
            st.image(str(IMG_DIR / sel), use_column_width=True)
        else:
            st.info("No zone plots found in outputs.")

# ---------- ADVANCED ANALYTICS ----------
if page == "Advanced Analytics":
    st.title("Advanced Analytics")
    st.markdown("Correlation, anomaly detection, Sankey of interactions, embedding clusters (optional).")

    # Correlation heatmap - events per hour vs agent activity
    if traces_df.empty:
        st.info("No traces available.")
    else:
        st.subheader("Correlation heatmap (agent activity vs hourly events)")
        # prepare matrix: agents x hours
        df2 = traces_df.dropna(subset=["time"]).copy()
        df2["hour"] = df2["time"].dt.hour
        mat = df2.pivot_table(index="agent", columns="hour", values="message", aggfunc="count", fill_value=0)
        # correlation between agents
        if mat.shape[0] >= 2:
            corr = mat.T.corr()
            fig = px.imshow(corr, title="Agent-to-Agent correlation (message counts by hour)")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.write("Not enough agents to compute correlation.")

    # Anomaly detection on latencies or on temperatures if sensor data exists
    st.subheader("Anomaly detection")
    lat_vals = []
    for p in traces_df["payload"].dropna():
        if isinstance(p, dict) and "latency" in p:
            try:
                lat_vals.append(float(p["latency"]))
            except:
                pass
    if lat_vals and SKLEARN_AVAILABLE:
        arr = np.array(lat_vals).reshape(-1,1)
        iso = IsolationForest(contamination=0.05, random_state=0)
        preds = iso.fit_predict(arr)
        out_df = pd.DataFrame({"latency": arr.flatten(), "anomaly": preds})
        fig = px.scatter(out_df.reset_index(), x="index", y="latency", color=out_df["anomaly"].map({1:"normal",-1:"anomaly"}), title="Latency anomalies")
        st.plotly_chart(fig, use_container_width=True)
    elif lat_vals:
        st.write("Latency values found but scikit-learn not available for anomaly detection.")
    else:
        st.write("No latency values detected for anomaly analysis.")

    # Clustering messages via embeddings (optional)
    st.subheader("Message clusters (optional, requires sentence-transformers)")
    if SENTEVAL_AVAILABLE and not traces_df.empty:
        corpus = traces_df["message"].fillna("").tolist()
        embs = SBERT_MODEL.encode(corpus, show_progress_bar=False)
        # simple kmeans clustering
        try:
            from sklearn.cluster import KMeans
            k = min(6, max(2, len(corpus)//10))
            km = KMeans(n_clusters=k, random_state=0).fit(embs)
            traces_df["cluster"] = km.labels_
            fig = px.scatter_3d(x=embs[:,0], y=embs[:,1], z=np.zeros(len(embs)), color=traces_df["cluster"].astype(str), title="Message clusters (proj 2 dims)")
            st.plotly_chart(fig, use_container_width=True)
        except Exception as e:
            st.write("Clustering failed:", e)
    else:
        st.write("Install `sentence-transformers` to enable message clustering.")

    # Sankey of agent flows (improved)
    st.subheader("Interaction Sankey (top flows)")
    # Build map of sender->receiver counts from traces payloads and messages
    flows = Counter()
    for t in traces:
        a = t.get("agent")
        p = t.get("payload", {}) or {}
        # find reply_to or receiver keys
        for k in ("reply_to","receiver","target","to"):
            if k in p:
                flows[(a, p[k])] += 1
    if flows:
        # trim to top 30
        items = sorted(flows.items(), key=lambda x: -x[1])[:30]
        nodes_map = {}
        src, tgt, val = [], [], []
        for (a,b),c in items:
            if a not in nodes_map: nodes_map[a]=len(nodes_map)
            if b not in nodes_map: nodes_map[b]=len(nodes_map)
            src.append(nodes_map[a]); tgt.append(nodes_map[b]); val.append(c)
        labels = [k for k,_ in sorted(nodes_map.items(), key=lambda x:x[1])]
        sank = go.Figure(go.Sankey(node=dict(label=labels), link=dict(source=src, target=tgt, value=val)))
        st.plotly_chart(sank, use_container_width=True)
    else:
        st.write("No flows found to build Sankey.")

# ---------- RUN PIPELINE ----------
if page == "Run Pipeline":
    st.title("Run Pipeline (Execute ucrias_main.py)")
    st.write("This will run the multi-agent pipeline script `ucrias_main.py` in a background thread and refresh outputs when done.")
    run_button = st.button("Run Pipeline Now")
    if run_button:
        if not UCRIAS_MAIN.exists():
            st.error("ucrias_main.py not found in project root. Place the runner script here to enable this feature.")
        else:
            st.info("Starting pipeline in background...")
            def run_and_notify():
                try:
                    # run python script (blocking). Streamlit may block on subprocess, so run in thread.
                    subprocess = __import__("subprocess")
                    p = subprocess.run(["python", str(UCRIAS_MAIN.resolve())], capture_output=True, text=True)
                    # save stdout & stderr to files in outputs
                    (OUTPUT_DIR / "pipeline_stdout.log").write_text(p.stdout)
                    (OUTPUT_DIR / "pipeline_stderr.log").write_text(p.stderr)
                except Exception as e:
                    (OUTPUT_DIR / "pipeline_stderr.log").write_text(str(e))
            th = threading.Thread(target=run_and_notify, daemon=True)
            th.start()
            st.success("Pipeline launched; check logs in ucrias_outputs when done.")
    st.markdown("### Pipeline Logs")
    if (OUTPUT_DIR / "pipeline_stdout.log").exists():
        st.subheader("Stdout (last 200 lines)")
        st.text("\n".join((OUTPUT_DIR / "pipeline_stdout.log").read_text().splitlines()[-200:]))
    if (OUTPUT_DIR / "pipeline_stderr.log").exists():
        st.subheader("Stderr (last 200 lines)")
        st.text("\n".join((OUTPUT_DIR / "pipeline_stderr.log").read_text().splitlines()[-200:]))

# ---------- Footer ----------
st.markdown("---")
st.caption("UCRIAS Dashboard — Advanced analytics, auto-refresh, LLM integration. Built to run locally or on Kaggle.")

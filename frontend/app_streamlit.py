import streamlit as st
import requests
import pandas as pd
import numpy as np
import altair as alt
import time
import tempfile
import shutil
from pathlib import Path

API = "http://127.0.0.1:8000"
REFRESH_SEC = 0.5
MAX_HISTORY = 500  

UPLOAD_DIR = Path("backend/uploads")

IMU_LABELS = [
    "Gyro X", "Gyro Y", "Gyro Z",
    "Accel X", "Accel Y", "Accel Z",
]

LEVEL_COLORS = {
    "CRITICAL": "#e74c3c",
    "WARNING":  "#f39c12",
    "WATCH":    "#3498db",
    "OK":       "#2ecc71",
}
LEVEL_ICONS = {
    "CRITICAL": "🔴",
    "WARNING":  "🟠",
    "WATCH":    "🔵",
    "OK":       "🟢",
}

st.set_page_config(
    page_title="UAV EWS — Early Warning System",
    page_icon="🛩️",
    layout="wide",
)

st.markdown("""
<style>
    /* Alert banner */
    .alert-banner {
        padding: 14px 20px;
        border-radius: 8px;
        font-weight: bold;
        text-align: center;
        margin-bottom: 12px;
        color: white;
    }
    .alert-banner .banner-title {
        font-size: 1.4em;
        margin-bottom: 4px;
    }
    .alert-banner .banner-detail {
        font-size: 0.95em;
        opacity: 0.92;
    }
    .alert-animate {
        animation: pulse 1.2s ease-in-out infinite;
    }
    @keyframes pulse {
        0%, 100% { opacity: 1; }
        50% { opacity: 0.65; }
    }
    .alert-ok      { background: #2ecc71; }
    .alert-watch   { background: #3498db; }
    .alert-warning { background: #f39c12; }
    .alert-critical{ background: #e74c3c; }

    /* Probability cards */
    .prob-card {
        border-radius: 10px;
        padding: 16px;
        text-align: center;
        color: white;
        margin-bottom: 8px;
        position: relative;
    }
    .prob-label { font-size: 0.9em; opacity: 0.9; }
    .prob-value { font-size: 2.2em; font-weight: bold; line-height: 1.2; }
    .prob-delta { font-size: 0.85em; margin-top: 2px; }
    .prob-thr   { font-size: 0.8em; opacity: 0.75; margin-top: 4px; }
    .prob-bar {
        height: 6px;
        border-radius: 3px;
        background: rgba(255,255,255,0.3);
        margin-top: 8px;
        overflow: hidden;
    }
    .prob-bar-fill {
        height: 100%;
        border-radius: 3px;
        background: white;
    }

    /* Stats box */
    .stat-box {
        background: #f8f9fa;
        border-radius: 8px;
        padding: 12px 16px;
        margin-bottom: 8px;
        border-left: 4px solid #3498db;
    }
    .stat-label { color: #666; font-size: 0.85em; }
    .stat-value { font-size: 1.1em; font-weight: bold; }
</style>
""", unsafe_allow_html=True)

if "history" not in st.session_state:
    st.session_state.history = []

if "last_step" not in st.session_state:
    st.session_state.last_step = -1

if "alert_counts" not in st.session_state:
    st.session_state.alert_counts = {"OK": 0, "WATCH": 0, "WARNING": 0, "CRITICAL": 0}

if "max_probs" not in st.session_state:
    st.session_state.max_probs = {"p10": 0.0, "p20": 0.0, "p30": 0.0}

if "prev_payload" not in st.session_state:
    st.session_state.prev_payload = None

if "uploaded_path" not in st.session_state:
    st.session_state.uploaded_path = None

def safe_get(path: str) -> dict:
    try:
        r = requests.get(API + path, timeout=2)
        if r.status_code == 200:
            return r.json()
    except Exception:
        pass
    return {}


def safe_post(path: str, body: dict | None = None) -> dict:
    try:
        r = requests.post(API + path, json=body or {}, timeout=2)
        if r.status_code == 200:
            return r.json()
        else:
            st.warning(f"Backend: {r.status_code} — {r.text}")
    except Exception:
        st.warning("Backend not responding")
    return {}


def prob_color(p: float, thr: float) -> str:
    if p >= thr:
        return "#e74c3c"
    if p >= thr * 0.7:
        return "#f39c12"
    if p >= thr * 0.4:
        return "#3498db"
    return "#2ecc71"


def format_time(steps: int, fs: int = 10) -> str:
    secs = steps / fs
    m, s = divmod(int(secs), 60)
    return f"{m}:{s:02d}"


def delta_str(current: float, previous: float | None) -> str:
    if previous is None:
        return ""
    d = current - previous
    if abs(d) < 0.001:
        return "→ 0.0%"
    arrow = "↑" if d > 0 else "↓"
    return f"{arrow} {abs(d):.1%}"


def save_uploaded_file(uploaded_file) -> str:
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    dest = UPLOAD_DIR / uploaded_file.name
    with open(dest, "wb") as f:
        f.write(uploaded_file.getbuffer())
    return str(dest)


def reset_session():
    st.session_state.history = []
    st.session_state.alert_counts = {"OK": 0, "WATCH": 0, "WARNING": 0, "CRITICAL": 0}
    st.session_state.max_probs = {"p10": 0.0, "p20": 0.0, "p30": 0.0}
    st.session_state.prev_payload = None
    st.session_state.last_step = -1

st.title("UAV Early Warning System")
st.caption("Real-time failure prediction — horizons: 10 s / 20 s / 30 s")

with st.sidebar:
    st.header("Controls")
    st.subheader("Telemetry file")
    file_mode = st.radio(
        "Source",
        ["Default (flight.tlog)", "Upload file"],
        horizontal=True,
        label_visibility="collapsed",
    )

    tlog_path = None
    if file_mode == "Upload file":
        uploaded = st.file_uploader(
            "Upload .tlog or .bag file",
            type=["tlog", "bag"],
            help="Select a MAVLink .tlog or ROS .bag telemetry file",
        )
        if uploaded is not None:
            saved_path = save_uploaded_file(uploaded)
            st.session_state.uploaded_path = saved_path
            st.success(f"Saved: {uploaded.name}")

        if st.session_state.uploaded_path:
            tlog_path = st.session_state.uploaded_path

    st.divider()

    col_start, col_pause, col_reset = st.columns(3)
    with col_start:
        btn_start = st.button("Start", type="primary", use_container_width=True)
    with col_pause:
        btn_pause = st.button("Pause", use_container_width=True)
    with col_reset:
        btn_reset = st.button("Reset", use_container_width=True)

    if btn_start:
        body = {"path": tlog_path} if tlog_path else {}
        safe_post("/control/start", body)
        reset_session()

    if btn_pause:
        safe_post("/control/pause")

    if btn_reset:
        safe_post("/control/reset")
        reset_session()

    st.divider()
    st.subheader("Thresholds")
    state_info = safe_get("/state/current")
    thresholds = state_info.get("thresholds", {})
    if thresholds:
        for h, v in sorted(thresholds.items(), key=lambda x: int(x[0])):
            st.text(f"H={h}s:  {v:.3f}")
    else:
        thresholds = {"10": 0.38, "20": 0.68, "30": 0.45}

state = safe_get("/state/current")

if not state:
    st.info("Waiting for backend... Start the server with:\n\n"
            "`uv run uvicorn backend.app:app --reload`")
    time.sleep(2)
    st.rerun()

running = state.get("running", False)
samples_collected = state.get("samples_collected", 0)
samples_required = state.get("samples_required", 75)
progress_flight = state.get("progress", 0.0)
total_steps = state.get("total_steps", 0)

if not running and state.get("current") is None:
    st.info("Press **Start** in the sidebar to begin inference.")
    time.sleep(REFRESH_SEC)
    st.rerun()

if running and samples_collected < samples_required:
    st.progress(
        samples_collected / max(samples_required, 1),
        text=f"Filling buffer: {samples_collected}/{samples_required} samples "
             f"({samples_collected / max(samples_required, 1) * 100:.0f}%)",
    )
    time.sleep(REFRESH_SEC)
    st.rerun()

payload = state.get("current")
if payload is None:
    st.info("Waiting for first prediction...")
    time.sleep(REFRESH_SEC)
    st.rerun()

step = payload["t"]
prev = st.session_state.prev_payload

if step != st.session_state.last_step:
    st.session_state.last_step = step

    rec = {
        "t": step,
        "p10": payload["p10"],
        "p20": payload["p20"],
        "p30": payload["p30"],
        "alert_level": payload["alert_level"],
    }
    st.session_state.history.append(rec)
    if len(st.session_state.history) > MAX_HISTORY:
        st.session_state.history = st.session_state.history[-MAX_HISTORY:]

    lvl = payload["alert_level"]
    st.session_state.alert_counts[lvl] = st.session_state.alert_counts.get(lvl, 0) + 1
    st.session_state.max_probs["p10"] = max(st.session_state.max_probs["p10"], payload["p10"])
    st.session_state.max_probs["p20"] = max(st.session_state.max_probs["p20"], payload["p20"])
    st.session_state.max_probs["p30"] = max(st.session_state.max_probs["p30"], payload["p30"])

    st.session_state.prev_payload = payload

alert_level = payload["alert_level"]
css_class = f"alert-{alert_level.lower()}"
animate = "alert-animate" if alert_level in ("CRITICAL", "WARNING") else ""
icon = LEVEL_ICONS.get(alert_level, "")

banner_title = {
    "CRITICAL": "CRITICAL — Failure predicted within 10 s",
    "WARNING":  "WARNING — Failure predicted within 20 s",
    "WATCH":    "WATCH — Elevated risk within 30 s",
    "OK":       "OK — No failure predicted",
}

st.markdown(
    f'<div class="alert-banner {css_class} {animate}">'
    f'  <div class="banner-title">{icon} {banner_title.get(alert_level, alert_level)}</div>'
    f'  <div class="banner-detail">'
    f'    P(10s) = {payload["p10"]:.1%} &nbsp;&nbsp;|&nbsp;&nbsp; '
    f'    P(20s) = {payload["p20"]:.1%} &nbsp;&nbsp;|&nbsp;&nbsp; '
    f'    P(30s) = {payload["p30"]:.1%} &nbsp;&nbsp;|&nbsp;&nbsp; '
    f'    Step {step} ({format_time(step)})'
    f'  </div>'
    f'</div>',
    unsafe_allow_html=True,
)

col10, col20, col30 = st.columns(3)

for col, h_sec, key in [
    (col10, "10", "p10"),
    (col20, "20", "p20"),
    (col30, "30", "p30"),
]:
    p = payload[key]
    thr_val = float(thresholds.get(h_sec, thresholds.get(int(h_sec), 0.5)))
    color = prob_color(p, thr_val)
    exceeded = p >= thr_val
    prev_p = prev[key] if prev else None
    delta = delta_str(p, prev_p)

    with col:
        st.markdown(
            f'<div class="prob-card" style="background:{color}">'
            f'  <div class="prob-label">H = {h_sec} s {"⚠ EXCEEDED" if exceeded else ""}</div>'
            f'  <div class="prob-value">{p:.1%}</div>'
            f'  <div class="prob-delta">{delta}</div>'
            f'  <div class="prob-thr">threshold: {thr_val:.1%}</div>'
            f'  <div class="prob-bar"><div class="prob-bar-fill" '
            f'       style="width:{min(p * 100, 100):.1f}%"></div></div>'
            f'</div>',
            unsafe_allow_html=True,
        )

st.subheader("Prediction timeline")

if st.session_state.history:
    df_hist = pd.DataFrame(st.session_state.history)
    df_hist["time_s"] = df_hist["t"] * 0.1

    # Melt for Altair
    df_melt = df_hist.melt(
        id_vars=["t", "time_s"],
        value_vars=["p10", "p20", "p30"],
        var_name="Horizon",
        value_name="Probability",
    )
    df_melt["Horizon"] = df_melt["Horizon"].map({
        "p10": "H=10s", "p20": "H=20s", "p30": "H=30s",
    })

    # Threshold data
    thr_data = []
    for h_key, h_label in [("10", "H=10s"), ("20", "H=20s"), ("30", "H=30s")]:
        thr_val = float(thresholds.get(h_key, thresholds.get(int(h_key), 0.5)))
        thr_data.append({"Horizon": h_label, "threshold": thr_val})
    df_thr = pd.DataFrame(thr_data)

    color_scale = alt.Scale(
        domain=["H=10s", "H=20s", "H=30s"],
        range=["#e74c3c", "#f39c12", "#3498db"],
    )

    # Main line
    line = (
        alt.Chart(df_melt)
        .mark_line(strokeWidth=2.5, interpolate="monotone")
        .encode(
            x=alt.X("time_s:Q", title="Time (s)",
                     scale=alt.Scale(domain=[df_hist["time_s"].min(),
                                             df_hist["time_s"].max()])),
            y=alt.Y("Probability:Q", scale=alt.Scale(domain=[0, 1]),
                     title="P(failure)"),
            color=alt.Color("Horizon:N", scale=color_scale),
        )
    )

    # Latest point marker
    df_last = df_melt[df_melt["t"] == df_melt["t"].max()]
    dots = (
        alt.Chart(df_last)
        .mark_circle(size=80)
        .encode(
            x="time_s:Q",
            y="Probability:Q",
            color=alt.Color("Horizon:N", scale=color_scale, legend=None),
        )
    )

    # Threshold rules
    rules = (
        alt.Chart(df_thr)
        .mark_rule(strokeDash=[6, 3], opacity=0.45, strokeWidth=1.5)
        .encode(
            y="threshold:Q",
            color=alt.Color("Horizon:N", scale=color_scale, legend=None),
        )
    )

    # Threshold labels (right side)
    thr_labels = (
        alt.Chart(df_thr)
        .mark_text(align="left", dx=5, fontSize=10, opacity=0.6)
        .encode(
            y="threshold:Q",
            text=alt.Text("Horizon:N"),
            color=alt.Color("Horizon:N", scale=color_scale, legend=None),
        )
    )

    chart = (line + dots + rules + thr_labels).properties(height=300).interactive()
    st.altair_chart(chart, use_container_width=True)

st.subheader("Session statistics")

stat_c1, stat_c2, stat_c3, stat_c4 = st.columns(4)

with stat_c1:
    st.markdown(
        f'<div class="stat-box">'
        f'  <div class="stat-label">Step / Total</div>'
        f'  <div class="stat-value">{step} / {total_steps}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        f'<div class="stat-box">'
        f'  <div class="stat-label">Flight time</div>'
        f'  <div class="stat-value">{format_time(step)} / {format_time(total_steps)}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

with stat_c2:
    st.markdown(
        f'<div class="stat-box">'
        f'  <div class="stat-label">Progress</div>'
        f'  <div class="stat-value">{progress_flight * 100:.1f}%</div>'
        f'</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        f'<div class="stat-box">'
        f'  <div class="stat-label">Current alert</div>'
        f'  <div class="stat-value">{LEVEL_ICONS.get(alert_level, "")} {alert_level}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

with stat_c3:
    st.markdown(
        f'<div class="stat-box">'
        f'  <div class="stat-label">Max P(10s)</div>'
        f'  <div class="stat-value">{st.session_state.max_probs["p10"]:.1%}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        f'<div class="stat-box">'
        f'  <div class="stat-label">Max P(20s)</div>'
        f'  <div class="stat-value">{st.session_state.max_probs["p20"]:.1%}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

with stat_c4:
    st.markdown(
        f'<div class="stat-box">'
        f'  <div class="stat-label">Max P(30s)</div>'
        f'  <div class="stat-value">{st.session_state.max_probs["p30"]:.1%}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )
    counts = st.session_state.alert_counts
    st.markdown(
        f'<div class="stat-box">'
        f'  <div class="stat-label">Total alerts</div>'
        f'  <div class="stat-value">'
        f'    {LEVEL_ICONS["CRITICAL"]} {counts["CRITICAL"]}  '
        f'    {LEVEL_ICONS["WARNING"]} {counts["WARNING"]}  '
        f'    {LEVEL_ICONS["WATCH"]} {counts["WATCH"]}'
        f'  </div>'
        f'</div>',
        unsafe_allow_html=True,
    )

total_steps_done = sum(counts.values())
if total_steps_done > 0:
    pct_ok = counts["OK"] / total_steps_done * 100
    pct_watch = counts["WATCH"] / total_steps_done * 100
    pct_warn = counts["WARNING"] / total_steps_done * 100
    pct_crit = counts["CRITICAL"] / total_steps_done * 100
    st.markdown(
        f'<div style="display:flex;height:12px;border-radius:6px;overflow:hidden;margin-bottom:16px">'
        f'  <div style="width:{pct_ok}%;background:#2ecc71" title="OK {pct_ok:.0f}%"></div>'
        f'  <div style="width:{pct_watch}%;background:#3498db" title="WATCH {pct_watch:.0f}%"></div>'
        f'  <div style="width:{pct_warn}%;background:#f39c12" title="WARNING {pct_warn:.0f}%"></div>'
        f'  <div style="width:{pct_crit}%;background:#e74c3c" title="CRITICAL {pct_crit:.0f}%"></div>'
        f'</div>',
        unsafe_allow_html=True,
    )
    st.caption(
        f"OK: {pct_ok:.0f}% | WATCH: {pct_watch:.0f}% | "
        f"WARNING: {pct_warn:.0f}% | CRITICAL: {pct_crit:.0f}%"
    )


with st.expander("IMU telemetry (current window)", expanded=False):
    imu_data = payload.get("imu_window")
    if imu_data:
        imu_df = pd.DataFrame(imu_data, columns=IMU_LABELS)
        imu_df["sample"] = range(len(imu_df))

        imu_melt = imu_df.melt(
            id_vars=["sample"],
            value_vars=IMU_LABELS,
            var_name="Sensor",
            value_name="Value",
        )

        imu_chart = (
            alt.Chart(imu_melt)
            .mark_line(strokeWidth=1.5, interpolate="monotone")
            .encode(
                x=alt.X("sample:Q", title="Sample"),
                y=alt.Y("Value:Q", title="Normalized value"),
                color=alt.Color("Sensor:N"),
            )
            .properties(height=250)
            .interactive()
        )
        st.altair_chart(imu_chart, use_container_width=True)
    else:
        st.info("No IMU data in payload.")

with st.expander("Alert log (last 20)", expanded=False):
    alerts_only = [
        r for r in st.session_state.history if r["alert_level"] != "OK"
    ]
    if alerts_only:
        for r in reversed(alerts_only[-20:]):
            lvl = r["alert_level"]
            ic = LEVEL_ICONS.get(lvl, "")
            st.text(
                f"{ic} t={r['t']:>5d} ({format_time(r['t'])})  "
                f"{lvl:<8s}  "
                f"P10={r['p10']:.3f}  P20={r['p20']:.3f}  P30={r['p30']:.3f}"
            )
    else:
        st.info("No alerts yet.")

st.divider()
st.caption(
    "UAV EWS | Keras Autoencoder + 3x LightGBM | "
    f"Refresh: {REFRESH_SEC}s | Buffer: {samples_required} steps"
)

if running:
    time.sleep(REFRESH_SEC)
    st.rerun()

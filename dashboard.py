import streamlit as st
import pandas as pd
import numpy as np
import json
import joblib
import os
import time
import tensorflow as tf
import paho.mqtt.client as mqtt
from queue import Queue
from datetime import datetime

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

# ─────────────────────────────────────────────
# CONFIG PAGE
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="TurboGuard AI",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ─────────────────────────────────────────────
# CSS — DARK INDUSTRIAL THEME
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Share+Tech+Mono&family=Barlow:wght@300;400;600;700&display=swap');

:root {
    --bg:        #0a0d12;
    --panel:     #111620;
    --border:    #1e2a3a;
    --accent:    #00c8ff;
    --green:     #00e676;
    --orange:    #ff9100;
    --red:       #ff1744;
    --text:      #c8d8e8;
    --muted:     #4a6075;
    --mono:      'Share Tech Mono', monospace;
    --sans:      'Barlow', sans-serif;
}

* { font-family: var(--sans); }
.stApp { background: var(--bg); color: var(--text); }
.block-container { padding: 1rem 2rem 2rem 2rem !important; max-width: 100% !important; }

/* Hide streamlit chrome */
header[data-testid="stHeader"] { display: none; }
.stDeployButton, #MainMenu { display: none; }
footer { display: none; }

/* ── HEADER BAR ── */
.hdr {
    display: flex; align-items: center; justify-content: space-between;
    border-bottom: 1px solid var(--border);
    padding: 0.6rem 0 1rem 0; margin-bottom: 1.4rem;
}
.hdr-logo {
    font-family: var(--mono); font-size: 1.4rem; letter-spacing: 4px;
    color: var(--accent); text-transform: uppercase;
}
.hdr-logo span { color: var(--text); font-size: 0.75rem; display: block; letter-spacing: 2px; margin-top: 2px; }
.hdr-time {
    font-family: var(--mono); font-size: 0.85rem; color: var(--muted);
    border: 1px solid var(--border); padding: 4px 12px; border-radius: 4px;
}
.hdr-status {
    display: flex; gap: 16px; align-items: center;
}
.dot { width: 8px; height: 8px; border-radius: 50%; display: inline-block; margin-right: 6px; }
.dot-green  { background: var(--green); box-shadow: 0 0 8px var(--green); animation: pulse 2s infinite; }
.dot-orange { background: var(--orange); box-shadow: 0 0 8px var(--orange); animation: pulse 1.2s infinite; }
.dot-red    { background: var(--red); box-shadow: 0 0 8px var(--red); animation: pulse 0.7s infinite; }
@keyframes pulse { 0%,100% { opacity:1; } 50% { opacity:.3; } }

/* ── METRIC CARDS ── */
.metric-card {
    background: var(--panel); border: 1px solid var(--border);
    border-radius: 8px; padding: 1rem 1.2rem;
    position: relative; overflow: hidden;
}
.metric-card::before {
    content: ''; position: absolute; top: 0; left: 0; right: 0; height: 2px;
}
.card-normal::before  { background: var(--green); }
.card-warning::before { background: var(--orange); }
.card-critical::before { background: var(--red); }

.metric-label { font-size: 0.7rem; letter-spacing: 2px; text-transform: uppercase; color: var(--muted); margin-bottom: 4px; }
.metric-value { font-family: var(--mono); font-size: 2.2rem; line-height: 1; }
.val-normal   { color: var(--green); }
.val-warning  { color: var(--orange); }
.val-critical { color: var(--red); }
.metric-sub   { font-size: 0.75rem; color: var(--muted); margin-top: 4px; }

/* ── SENSOR CARDS ── */
.sensor-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; }
.sensor-card {
    background: var(--panel); border: 1px solid var(--border);
    border-radius: 6px; padding: 10px 14px;
}
.sensor-name { font-size: 0.7rem; letter-spacing: 1.5px; text-transform: uppercase; color: var(--muted); }
.sensor-val  { font-family: var(--mono); font-size: 1.15rem; margin: 2px 0; }
.sensor-bar  { height: 2px; border-radius: 1px; margin-top: 6px; background: var(--border); position: relative; }
.sensor-fill { height: 100%; border-radius: 1px; transition: width .4s; }

/* ── FAULT BOX ── */
.fault-box {
    background: #1a0a0d; border: 1px solid var(--red);
    border-radius: 8px; padding: 1rem 1.4rem;
    animation: flicker 1.5s infinite;
}
@keyframes flicker { 0%,100%{border-color:var(--red)} 50%{border-color:#7f0c20} }
.fault-title { font-family: var(--mono); color: var(--red); font-size: 0.8rem; letter-spacing: 3px; margin-bottom: 8px; }
.fault-sensor { font-size: 1.1rem; font-weight: 700; color: #fff; }
.fault-dev    { font-family: var(--mono); font-size: 0.85rem; color: var(--orange); margin-top: 4px; }

.warn-box {
    background: #120e00; border: 1px solid var(--orange);
    border-radius: 8px; padding: 1rem 1.4rem;
}
.warn-title { font-family: var(--mono); color: var(--orange); font-size: 0.8rem; letter-spacing: 3px; margin-bottom: 8px; }

/* ── TOP3 BARS ── */
.top3-item { margin: 6px 0; }
.top3-name { font-size: 0.72rem; color: var(--muted); margin-bottom: 3px; }
.top3-track { height: 6px; background: var(--border); border-radius: 3px; }
.top3-fill  { height: 6px; border-radius: 3px; transition: width .6s; }

/* ── ALERTS LOG ── */
.alert-log {
    background: var(--panel); border: 1px solid var(--border);
    border-radius: 8px; padding: 1rem; max-height: 220px; overflow-y: auto;
}
.alert-item { font-family: var(--mono); font-size: 0.75rem; padding: 4px 0; border-bottom: 1px solid var(--border); }
.alert-critical { color: var(--red); }
.alert-warning  { color: var(--orange); }
.alert-normal   { color: var(--green); }
.alert-time     { color: var(--muted); margin-right: 10px; }

/* ── SECTION TITLE ── */
.sec-title {
    font-family: var(--mono); font-size: 0.72rem; letter-spacing: 3px;
    text-transform: uppercase; color: var(--muted);
    border-bottom: 1px solid var(--border); padding-bottom: 6px; margin-bottom: 12px;
}

/* chart override */
[data-testid="stMetric"] { display: none; }
div[data-testid="column"] > div { gap: 0 !important; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────
feature_cols = ["s2","s3","s4","s7","s11","s12","s15","s20","s21"]

sensor_names = {
    "s2":  "Temp. Compresseur",
    "s3":  "Pression Compresseur",
    "s4":  "Temp. Turbine",
    "s7":  "Pression Haute",
    "s11": "Temp. Cœur Moteur",
    "s12": "Temp. Sortie Turbine",
    "s15": "Débit Carburant",
    "s20": "Pression Sortie",
    "s21": "Vitesse Rotation"
}

NORMAL_VALUES = {
    "s2": 641.82, "s3": 1589.70, "s4": 1400.60,
    "s7": 554.36, "s11": 47.47,  "s12": 521.66,
    "s15": 8.4195,"s20": 39.06,  "s21": 23.419,
}

ALERT_THRESHOLDS = {
    "s2":0.5,"s3":1.5,"s4":1.5,"s7":1.0,
    "s11":1.5,"s12":1.5,"s15":2.0,"s20":2.0,"s21":2.0,
}

SEQ_LENGTH = 50

# ─────────────────────────────────────────────
# SESSION STATE
# ─────────────────────────────────────────────
for key, default in [
    ("sequence", []),
    ("rul_history", []),
    ("alert_log", []),
    ("current_unit", None),
    ("last_rul", None),
    ("last_status", "NORMAL"),
    ("last_faulty", None),
    ("last_deviations", {}),
]:
    if key not in st.session_state:
        st.session_state[key] = default

# Queue persistante dans session_state — survit aux reruns
if "data_queue" not in st.session_state:
    st.session_state.data_queue = Queue()

# ─────────────────────────────────────────────
# MODEL + SCALER
# ─────────────────────────────────────────────
@st.cache_resource
def load_model():
    m = tf.keras.models.load_model("model.keras", compile=False)
    s = joblib.load("scaler.pkl")
    return m, s

model, scaler = load_model()

# ─────────────────────────────────────────────
# MQTT
# ─────────────────────────────────────────────
data_queue = Queue()

def on_message(client, userdata, msg):
    try:
        data_queue.put(json.loads(msg.payload.decode()))
    except:
        pass

@st.cache_resource
def init_mqtt():
    c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
    c.on_message = on_message
    c.connect("localhost", 1883, 60)
    c.subscribe("sensors/data")
    c.loop_start()
    return c

init_mqtt()

# ─────────────────────────────────────────────
# DRAIN QUEUE + PREDICT
# ─────────────────────────────────────────────
new_data_received = False  # ← FIX : tracker si nouvelles données

while not data_queue.empty():
    new_data_received = True  # ← FIX
    data = data_queue.get()

    unit_id = data.get("unit", None)
    if unit_id is not None and unit_id != st.session_state.current_unit:
        st.session_state.current_unit = unit_id
        st.session_state.sequence = []

    row = [data[f] for f in feature_cols]
    st.session_state.sequence.append(row)

    if len(st.session_state.sequence) >= SEQ_LENGTH:
        X = pd.DataFrame(st.session_state.sequence[-SEQ_LENGTH:], columns=feature_cols)
        X_scaled = scaler.transform(X).reshape(1, SEQ_LENGTH, len(feature_cols))

        outputs = model.predict(X_scaled, verbose=0)
        rul = float(outputs[0][0][0]) if isinstance(outputs, list) else float(outputs[0][0])

        st.session_state.last_rul = rul
        st.session_state.rul_history.append(rul)
        if len(st.session_state.rul_history) > 200:
            st.session_state.rul_history = st.session_state.rul_history[-200:]

        if rul < 10:
            status = "CRITICAL"
        elif rul < 20:
            status = "WARNING"
        else:
            status = "NORMAL"

        st.session_state.last_status = status

        # Fault detection
        devs = {}
        for i, f in enumerate(feature_cols):
            devs[f] = abs((row[i] - NORMAL_VALUES[f]) / NORMAL_VALUES[f]) * 100
        faulty = max(devs, key=devs.get)
        st.session_state.last_faulty = faulty
        st.session_state.last_deviations = devs

        # Log alert
        if status != "NORMAL":
            ts = datetime.now().strftime("%H:%M:%S")
            entry = {
                "time": ts, "status": status, "rul": rul,
                "sensor": sensor_names[faulty], "dev": devs[faulty]
            }
            st.session_state.alert_log.insert(0, entry)
            if len(st.session_state.alert_log) > 50:
                st.session_state.alert_log = st.session_state.alert_log[:50]

# ← FIX : rerun immédiat si nouvelles données reçues
if new_data_received:
    st.rerun()

# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────
def status_class(s):
    return {"NORMAL":"normal","WARNING":"warning","CRITICAL":"critical"}.get(s,"normal")

def status_dot(s):
    return {"NORMAL":"dot-green","WARNING":"dot-orange","CRITICAL":"dot-red"}.get(s,"dot-green")

def status_icon(s):
    return {"NORMAL":"🟢","WARNING":"🟠","CRITICAL":"🔴"}.get(s,"🟢")

last_row = st.session_state.sequence[-1] if st.session_state.sequence else None
status   = st.session_state.last_status
sc       = status_class(status)

# ─────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────
st.markdown(f"""
<div class="hdr">
  <div class="hdr-logo">⚙ TURBOGUARD<span>PREDICTIVE MAINTENANCE AI — ENGINE HEALTH MONITOR</span></div>
  <div class="hdr-status">
    <span><span class="dot {status_dot(status)}"></span>
    <span style="font-family:var(--mono);font-size:.8rem;letter-spacing:2px">{status}</span></span>
    {'<span style="font-family:var(--mono);font-size:.8rem;color:var(--muted)">UNIT #' + str(st.session_state.current_unit) + '</span>' if st.session_state.current_unit else ''}
  </div>
  <div class="hdr-time">{datetime.now().strftime("%Y-%m-%d  %H:%M:%S")}</div>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# ROW 1 — KPI CARDS
# ─────────────────────────────────────────────
c1, c2, c3, c4 = st.columns(4)

rul_val  = st.session_state.last_rul
rul_disp = f"{rul_val:.1f}" if rul_val is not None else "—"

with c1:
    st.markdown(f"""
    <div class="metric-card card-{sc}">
      <div class="metric-label">RUL Prédit</div>
      <div class="metric-value val-{sc}">{rul_disp}</div>
      <div class="metric-sub">cycles restants estimés</div>
    </div>""", unsafe_allow_html=True)

with c2:
    st.markdown(f"""
    <div class="metric-card card-{sc}">
      <div class="metric-label">État Moteur</div>
      <div class="metric-value val-{sc}" style="font-size:1.5rem;margin-top:8px">{status_icon(status)} {status}</div>
      <div class="metric-sub">seuil WARNING &lt;20 | CRITICAL &lt;10</div>
    </div>""", unsafe_allow_html=True)

with c3:
    nb_data = len(st.session_state.sequence)
    ready   = "OUI" if nb_data >= SEQ_LENGTH else f"{nb_data}/{SEQ_LENGTH}"
    st.markdown(f"""
    <div class="metric-card card-normal">
      <div class="metric-label">Données Reçues</div>
      <div class="metric-value val-normal">{nb_data}</div>
      <div class="metric-sub">séquence IA prête : {ready}</div>
    </div>""", unsafe_allow_html=True)

with c4:
    n_alerts = len(st.session_state.alert_log)
    ac = "card-critical" if n_alerts > 0 else "card-normal"
    vc = "val-critical"  if n_alerts > 0 else "val-normal"
    st.markdown(f"""
    <div class="metric-card {ac}">
      <div class="metric-label">Alertes Totales</div>
      <div class="metric-value {vc}">{n_alerts}</div>
      <div class="metric-sub">depuis le démarrage</div>
    </div>""", unsafe_allow_html=True)

st.markdown("<div style='height:18px'></div>", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# ROW 2 — GRAPH RUL + CAPTEUR RESPONSABLE
# ─────────────────────────────────────────────
col_left, col_right = st.columns([2, 1])

with col_left:
    st.markdown('<div class="sec-title">// ÉVOLUTION RUL EN TEMPS RÉEL</div>', unsafe_allow_html=True)

    if st.session_state.rul_history:
        df_rul = pd.DataFrame({"RUL": st.session_state.rul_history})
        st.line_chart(df_rul, height=200, color=["#00c8ff"])
    else:
        st.markdown("""
        <div style='height:200px;background:var(--panel);border:1px solid var(--border);
        border-radius:8px;display:flex;align-items:center;justify-content:center;
        font-family:var(--mono);color:var(--muted);font-size:.8rem;letter-spacing:2px'>
        EN ATTENTE DE DONNÉES...</div>""", unsafe_allow_html=True)

with col_right:
    st.markdown('<div class="sec-title">// DIAGNOSTIC PANNE</div>', unsafe_allow_html=True)

    if rul_val is not None and status != "NORMAL" and st.session_state.last_faulty:
        faulty  = st.session_state.last_faulty
        devs    = st.session_state.last_deviations
        box_cls = "fault-box" if status == "CRITICAL" else "warn-box"
        ttl_cls = "fault-title" if status == "CRITICAL" else "warn-title"
        icon    = "🚨" if status == "CRITICAL" else "⚠️"

        # top 3
        sorted_devs = sorted(devs.items(), key=lambda x: x[1], reverse=True)[:3]
        max_dev = sorted_devs[0][1] if sorted_devs else 1

        bars_html = ""
        for k, dv in sorted_devs:
            pct   = min(dv / max(max_dev, 1) * 100, 100)
            color = "var(--red)" if dv > ALERT_THRESHOLDS.get(k, 1.5) else "var(--orange)"
            bars_html += f"""
            <div class="top3-item">
              <div class="top3-name">{sensor_names[k]}</div>
              <div class="top3-track">
                <div class="top3-fill" style="width:{pct:.0f}%;background:{color}"></div>
              </div>
              <div style="font-family:var(--mono);font-size:.7rem;color:{color};margin-top:2px">{dv:.2f}% déviation</div>
            </div>"""

        st.markdown(f"""
        <div class="{box_cls}">
          <div class="{ttl_cls}">{icon} CAPTEUR RESPONSABLE</div>
          <div class="fault-sensor">{sensor_names[faulty]}</div>
          <div class="fault-dev">+{devs[faulty]:.2f}% / nominal</div>
          <div style="margin-top:14px">{bars_html}</div>
          {'<div style="font-family:var(--mono);color:var(--red);font-size:.8rem;letter-spacing:2px;margin-top:14px;text-align:center">⚡ MAINTENANCE IMMÉDIATE ⚡</div>' if status == "CRITICAL" else ""}
        </div>""", unsafe_allow_html=True)
    elif rul_val is None:
        st.markdown("""
        <div style='background:var(--panel);border:1px solid var(--border);border-radius:8px;
        padding:1rem;font-family:var(--mono);color:var(--muted);font-size:.8rem;letter-spacing:2px;text-align:center'>
        EN ATTENTE DE 50 MESURES...</div>""", unsafe_allow_html=True)
    else:
        st.markdown("""
        <div style='background:var(--panel);border:1px solid var(--green);border-radius:8px;
        padding:1rem;text-align:center'>
        <div style="font-family:var(--mono);color:var(--green);font-size:.8rem;letter-spacing:3px">✅ AUCUNE ANOMALIE</div>
        <div style="color:var(--muted);font-size:.75rem;margin-top:6px">Tous les capteurs dans les limites nominales</div>
        </div>""", unsafe_allow_html=True)

st.markdown("<div style='height:18px'></div>", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# ROW 3 — SENSOR CARDS
# ─────────────────────────────────────────────
st.markdown('<div class="sec-title">// VALEURS CAPTEURS EN TEMPS RÉEL</div>', unsafe_allow_html=True)

if last_row:
    devs = st.session_state.last_deviations
    cols = st.columns(9)

    for i, (f, col) in enumerate(zip(feature_cols, cols)):
        val    = last_row[i]
        nom    = NORMAL_VALUES[f]
        dev    = devs.get(f, abs((val - nom) / nom * 100))
        thresh = ALERT_THRESHOLDS.get(f, 1.5)
        pct    = min(dev / (thresh * 3) * 100, 100)

        if dev > thresh * 2:
            col_fill = "var(--red)"
            val_col  = "#ff1744"
        elif dev > thresh:
            col_fill = "var(--orange)"
            val_col  = "#ff9100"
        else:
            col_fill = "var(--green)"
            val_col  = "#00e676"

        # Format value
        if f in ["s15"]:
            disp = f"{val:.4f}"
        elif f in ["s21","s20"]:
            disp = f"{val:.3f}"
        else:
            disp = f"{val:.1f}"

        with col:
            st.markdown(f"""
            <div class="sensor-card">
              <div class="sensor-name">{sensor_names[f].replace(' ', '<br>')}</div>
              <div class="sensor-val" style="color:{val_col}">{disp}</div>
              <div class="sensor-bar">
                <div class="sensor-fill" style="width:{pct:.0f}%;background:{col_fill}"></div>
              </div>
              <div style="font-family:var(--mono);font-size:.62rem;color:var(--muted);margin-top:4px">
                Δ {dev:.1f}%
              </div>
            </div>""", unsafe_allow_html=True)
else:
    st.markdown("""
    <div style='background:var(--panel);border:1px solid var(--border);border-radius:8px;
    padding:1.5rem;font-family:var(--mono);color:var(--muted);font-size:.8rem;letter-spacing:2px;text-align:center'>
    EN ATTENTE DES PREMIÈRES DONNÉES MQTT...</div>""", unsafe_allow_html=True)

st.markdown("<div style='height:18px'></div>", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# ROW 4 — GRAPH CAPTEUR + LOG ALERTES
# ─────────────────────────────────────────────
col_g, col_log = st.columns([3, 2])

with col_g:
    st.markdown('<div class="sec-title">// HISTORIQUE CAPTEUR</div>', unsafe_allow_html=True)

    if len(st.session_state.sequence) > 1:
        df_seq = pd.DataFrame(st.session_state.sequence, columns=feature_cols)

        capteur_sel = st.selectbox(
            "", list(sensor_names.values()), label_visibility="collapsed"
        )
        col_sel = [k for k, v in sensor_names.items() if v == capteur_sel][0]
        st.line_chart(df_seq[col_sel], height=160, color=["#00c8ff"])
    else:
        st.markdown("""
        <div style='height:160px;background:var(--panel);border:1px solid var(--border);
        border-radius:8px;display:flex;align-items:center;justify-content:center;
        font-family:var(--mono);color:var(--muted);font-size:.8rem'>
        EN ATTENTE...</div>""", unsafe_allow_html=True)

with col_log:
    st.markdown('<div class="sec-title">// JOURNAL DES ALERTES</div>', unsafe_allow_html=True)

    if st.session_state.alert_log:
        items_html = ""
        for a in st.session_state.alert_log[:15]:
            cls  = "alert-critical" if a["status"] == "CRITICAL" else "alert-warning"
            icon = "🔴" if a["status"] == "CRITICAL" else "🟠"
            items_html += f"""
            <div class="alert-item {cls}">
              <span class="alert-time">{a['time']}</span>
              {icon} {a['status']} — RUL:{a['rul']:.1f} — {a['sensor']} (+{a['dev']:.1f}%)
            </div>"""
        st.markdown(f'<div class="alert-log">{items_html}</div>', unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="alert-log" style="display:flex;align-items:center;justify-content:center;height:80px">
          <span style="font-family:var(--mono);color:var(--muted);font-size:.8rem;letter-spacing:2px">
          AUCUNE ALERTE ENREGISTRÉE</span>
        </div>""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# AUTO REFRESH — FIX : st.rerun() natif au lieu du JS
# ─────────────────────────────────────────────
time.sleep(0.5)
st.rerun()
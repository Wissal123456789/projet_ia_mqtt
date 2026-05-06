import paho.mqtt.client as mqtt
import json
import time
import pandas as pd

# =========================
# MQTT SETUP
# =========================
client = mqtt.Client()
client.connect("localhost", 1883, 60)

# =========================
# LOAD REAL DATA (CMAPSS)
# =========================
df = pd.read_csv("train_FD001.txt", sep=r"\s+", header=None)

df.columns = ["unit", "cycle"] + \
             [f"op{i}" for i in range(1, 4)] + \
             [f"s{i}" for i in range(1, 22)]

# capteurs utilisés par ton modèle
feature_cols = ["s2","s3","s4","s7","s11","s12","s15","s20","s21"]

df = df[["unit", "cycle"] + feature_cols]

# =========================
# SIMULATION STREAM REAL DATA
# =========================
for _, row in df.iterrows():

    data = {
        "unit": int(row["unit"]),
        "cycle": int(row["cycle"])
    }

    for f in feature_cols:
        data[f] = float(row[f])

    client.publish("sensors/data", json.dumps(data))

    print("📡 envoyé:", data)

    time.sleep(0.8)
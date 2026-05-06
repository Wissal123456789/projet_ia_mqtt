import json
import numpy as np
import pandas as pd
import paho.mqtt.client as mqtt
import tensorflow as tf
import joblib

# =========================
# LOAD MODEL
# =========================
model = tf.keras.models.load_model("model.keras", compile=False)
scaler = joblib.load("scaler.pkl")

SEQ_LENGTH = 50

feature_cols = ["s2","s3","s4","s7","s11","s12","s15","s20","s21"]

sensor_names = {
    "s2":  "Température compresseur",
    "s3":  "Pression compresseur",
    "s4":  "Température turbine",
    "s7":  "Pression haute",
    "s11": "Température cœur moteur",
    "s12": "Température sortie turbine",
    "s15": "Débit carburant",
    "s20": "Pression sortie",
    "s21": "Vitesse rotation"
}

# =========================
# 📐 VALEURS NORMALES (moteur sain)
# Ces valeurs servent de référence pour détecter l'écart
# =========================
NORMAL_VALUES = {
    "s2":  641.82,
    "s3":  1589.70,
    "s4":  1400.60,
    "s7":  554.36,
    "s11": 47.47,
    "s12": 521.66,
    "s15": 8.4195,
    "s20": 39.06,
    "s21": 23.419,
}

# Seuils d'alerte par capteur (±X% de déviation = anomalie)
ALERT_THRESHOLDS = {
    "s2":  0.5,    # ±0.5% acceptable
    "s3":  1.5,
    "s4":  1.5,
    "s7":  1.0,
    "s11": 1.5,
    "s12": 1.5,
    "s15": 2.0,
    "s20": 2.0,
    "s21": 2.0,
}

sequence = []
current_unit = None   # suivi de l'unité courante

# =========================
# 🔍 DÉTECTION CAPTEUR DÉFAILLANT
# Calcule l'écart % de chaque capteur par rapport au normal
# =========================
def detect_faulty_sensor(raw_row):
    deviations = {}
    for i, f in enumerate(feature_cols):
        normal = NORMAL_VALUES[f]
        current = raw_row[i]
        deviation_pct = abs((current - normal) / normal) * 100
        deviations[f] = deviation_pct

    # Capteur avec la plus grande déviation
    faulty = max(deviations, key=deviations.get)
    return faulty, deviations

# =========================
# MQTT CALLBACK
# =========================
def on_message(client, userdata, msg):
    global sequence, current_unit

    data = json.loads(msg.payload.decode())

    # Reset séquence si nouvelle unité
    unit_id = data.get("unit", None)
    if unit_id is not None and unit_id != current_unit:
        if current_unit is not None:
            print(f"\n🔄 Nouvelle unité (U{current_unit} → U{unit_id}) — séquence réinitialisée")
        current_unit = unit_id
        sequence = []

    row = [data[f] for f in feature_cols]
    sequence.append(row)

    print("\n📡 CAPTEURS:")
    for i, f in enumerate(feature_cols):
        print(f"  {sensor_names[f]}: {row[i]:.5f}")

    if len(sequence) >= SEQ_LENGTH:

        X = pd.DataFrame(sequence[-SEQ_LENGTH:], columns=feature_cols)
        X_scaled = scaler.transform(X)
        X_scaled = X_scaled.reshape((1, SEQ_LENGTH, len(feature_cols)))

        outputs = model.predict(X_scaled, verbose=0)

        # Gestion mono ou multi-output
        if isinstance(outputs, list):
            rul = float(outputs[0][0][0])
        else:
            rul = float(outputs[0][0])

        # =========================
        # STATUS
        # =========================
        if rul < 10:
            status = "CRITICAL 🔴"
        elif rul < 20:
            status = "WARNING 🟠"
        else:
            status = "NORMAL 🟢"

        print("\n🔥 RESULTAT IA")
        print(f"  RUL   : {rul:.2f} cycles")
        print(f"  Etat  : {status}")

        # =========================
        # 🎯 CAPTEUR RESPONSABLE
        # Affiché seulement si WARNING ou CRITICAL
        # =========================
        if rul < 20:
            faulty_key, deviations = detect_faulty_sensor(row)
            faulty_name = sensor_names[faulty_key]
            dev_pct = deviations[faulty_key]

            print(f"\n⚠️  CAPTEUR RESPONSABLE:")
            print(f"  → {faulty_name}")
            print(f"  → Déviation: {dev_pct:.2f}% par rapport au normal")

            # Affiche le top 3 des capteurs les plus déviants
            sorted_devs = sorted(deviations.items(), key=lambda x: x[1], reverse=True)
            print(f"\n  📊 TOP 3 capteurs déviants:")
            for rank, (key, dev) in enumerate(sorted_devs[:3], 1):
                flag = "🔴" if dev > ALERT_THRESHOLDS[key] else "🟡"
                print(f"    {rank}. {sensor_names[key]}: {dev:.2f}% {flag}")

        if rul < 10:
            print("\n  🚨 MAINTENANCE IMMÉDIATE REQUISE 🚨")

        print("=================================")

# =========================
# MQTT SETUP
# =========================
client = mqtt.Client()
client.on_message = on_message

client.connect("localhost", 1883, 60)
client.subscribe("sensors/data")

print("📡 En attente des données...")
client.loop_forever()
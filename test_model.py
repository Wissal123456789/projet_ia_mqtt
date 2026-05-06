import numpy as np
import pandas as pd
import tensorflow as tf
import joblib
from sklearn.metrics import mean_squared_error

# =========================
# 🧠 CAPTEURS
# =========================
sensor_mapping = {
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

feature_cols = list(sensor_mapping.keys())
SEQ_LENGTH = 50

# =========================
# 📥 LOAD MODEL + SCALER
# =========================
model = tf.keras.models.load_model("model.keras")
scaler = joblib.load("scaler.pkl")

# =========================
# 📥 LOAD DATA
# =========================
test_df  = pd.read_csv("test_FD001.txt", sep=r"\s+", header=None)
rul_test = pd.read_csv("RUL_FD001.txt", header=None)

cols = ["unit", "cycle"] + [f"op{i}" for i in range(1, 4)] + [f"s{i}" for i in range(1, 22)]
test_df.columns = cols

# =========================
# 🧹 CLEAN
# =========================
test_df.drop(columns=["op1", "op2", "op3"], inplace=True)

# garder uniquement capteurs utiles
test_df = test_df[["unit", "cycle"] + feature_cols]

# =========================
# ⚖️ SCALING
# =========================
test_df[feature_cols] = scaler.transform(test_df[feature_cols])

# =========================
# 🎯 RUL TEST
# =========================
test_max = test_df.groupby("unit")["cycle"].max().reset_index()
test_max.columns = ["unit", "max_cycle"]

test_max["RUL_true"] = rul_test[0].values

test_df = test_df.merge(test_max, on="unit")

test_df["RUL"] = test_df["RUL_true"] + (test_df["max_cycle"] - test_df["cycle"])
test_df["RUL"] = test_df["RUL"].clip(upper=125)

# =========================
# 🔁 SEQUENCES
# =========================
def create_sequences(df):
    X, y = [], []

    for unit in df["unit"].unique():
        data = df[df["unit"] == unit]

        if len(data) < SEQ_LENGTH:
            continue

        for i in range(len(data) - SEQ_LENGTH):
            X.append(data.iloc[i:i+SEQ_LENGTH][feature_cols].values)
            y.append(data.iloc[i+SEQ_LENGTH]["RUL"])

    return np.array(X), np.array(y)

X_test, y_test = create_sequences(test_df)

# =========================
# 🤖 PREDICTION (2 OUTPUTS)
# =========================
rul_pred, sensor_pred = model.predict(X_test)

# =========================
# 📊 EVALUATION RUL
# =========================
rmse = np.sqrt(mean_squared_error(y_test, rul_pred))
print("RMSE FINAL:", rmse)

# =========================
# 🔍 ANALYSE CAPTEURS
# =========================
print("\n🔍 Capteur responsable (exemples):\n")

for i in range(5):  # afficher 5 exemples
    idx = np.argmax(sensor_pred[i])
    sensor_name = feature_cols[idx]

    print(f"Sample {i+1}:")
    print("👉 Capteur critique:", sensor_mapping[sensor_name])
    print("👉 Importance:", sensor_pred[i][idx])
    print("----------------------")
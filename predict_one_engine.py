import numpy as np
import pandas as pd
import tensorflow as tf
import joblib

# =========================
# 📥 LOAD MODEL + SCALER
# =========================
model = tf.keras.models.load_model("model.keras")
scaler = joblib.load("scaler.pkl")

# =========================
# 📥 LOAD DATA
# =========================
train_df = pd.read_csv("train_FD001.txt", sep=r"\s+", header=None)
test_df  = pd.read_csv("test_FD001.txt", sep=r"\s+", header=None)

cols = ["unit", "cycle"] + \
       [f"op{i}" for i in range(1, 4)] + \
       [f"s{i}" for i in range(1, 22)]

train_df.columns = cols
test_df.columns = cols

# =========================
# 🧹 CLEAN DATA
# =========================
train_df.drop(columns=["op1", "op2", "op3"], inplace=True)
test_df.drop(columns=["op1", "op2", "op3"], inplace=True)

cols_drop = ["s1", "s5", "s6", "s10", "s16", "s18", "s19"]
train_df.drop(columns=cols_drop, inplace=True)
test_df.drop(columns=cols_drop, inplace=True)

# =========================
# 📊 FEATURES
# =========================
feature_cols = [c for c in train_df.columns if c.startswith("s")]

# =========================
# ⚖️ SCALING
# =========================
test_df[feature_cols] = scaler.transform(test_df[feature_cols])

# =========================
# 🔁 PARAMÈTRE SEQUENCE
# =========================
SEQ_LENGTH = 50

# =========================
# 🎯 CHOIX MOTEUR
# =========================
engine_id = 1

data = test_df[test_df["unit"] == engine_id]

# =========================
# 🧠 GESTION SEQUENCE (FIX)
# =========================
if len(data) >= SEQ_LENGTH:
    data_seq = data.tail(SEQ_LENGTH)
else:
    pad = pd.concat([data.iloc[[0]]] * (SEQ_LENGTH - len(data)))
    data_seq = pd.concat([pad, data], axis=0)

# =========================
# 📦 PREPARATION INPUT
# =========================
X = data_seq[feature_cols].values
X = X.reshape(1, SEQ_LENGTH, len(feature_cols))

# =========================
# 🤖 PREDICTION
# =========================
pred = model.predict(X)

# =========================
# 📊 RESULTAT
# =========================
print("🔧 Moteur ID :", engine_id)
print("⏳ RUL estimé :", float(pred[0][0]))
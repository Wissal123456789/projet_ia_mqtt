import pandas as pd
import numpy as np
import tensorflow as tf
import joblib

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

# =========================
# 🧠 0. CAPTEURS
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

# =========================
# 📥 1. LOAD DATA
# =========================
train_df = pd.read_csv("train_FD001.txt", sep=r"\s+", header=None)
test_df  = pd.read_csv("test_FD001.txt", sep=r"\s+", header=None)

cols = ["unit", "cycle"] + [f"op{i}" for i in range(1, 4)] + [f"s{i}" for i in range(1, 22)]

train_df.columns = cols
test_df.columns = cols

# =========================
# 🧹 2. CLEAN
# =========================
train_df.drop(columns=["op1", "op2", "op3"], inplace=True)
test_df.drop(columns=["op1", "op2", "op3"], inplace=True)

# =========================
# 🎯 3. RUL TRAIN
# =========================
max_cycle = train_df.groupby("unit")["cycle"].max().reset_index()
max_cycle.columns = ["unit", "max_cycle"]

train_df = train_df.merge(max_cycle, on="unit")
train_df["RUL"] = (train_df["max_cycle"] - train_df["cycle"]).clip(upper=125)

# =========================
# 🎯 4. RUL TEST
# =========================
rul_test = pd.read_csv("RUL_FD001.txt", header=None)
rul_test.columns = ["RUL"]

test_max = test_df.groupby("unit")["cycle"].max().reset_index()
test_max.columns = ["unit", "max_cycle"]

test_max["RUL"] = rul_test["RUL"]

test_df = test_df.merge(test_max, on="unit")
test_df["RUL"] = (test_df["RUL"] + (test_df["max_cycle"] - test_df["cycle"])).clip(upper=125)

# =========================
# 🧹 5. KEEP FEATURES
# =========================
train_df = train_df[["unit", "cycle", "RUL"] + feature_cols]
test_df  = test_df[["unit", "cycle", "RUL"] + feature_cols]

# =========================
# ⚖️ 6. SCALING
# =========================
scaler = MinMaxScaler()
scaler.fit(train_df[feature_cols])

train_df[feature_cols] = scaler.transform(train_df[feature_cols])
test_df[feature_cols]  = scaler.transform(test_df[feature_cols])

joblib.dump(scaler, "scaler.pkl")

# =========================
# 🔥 7. SENSOR IMPORTANCE (AUTO)
# =========================
def compute_sensor_importance(df):
    imp = df[feature_cols].diff().abs()
    imp = imp.fillna(0)
    imp = imp / (imp.sum(axis=1).values.reshape(-1,1) + 1e-6)
    return imp

train_imp = compute_sensor_importance(train_df)
test_imp  = compute_sensor_importance(test_df)

# =========================
# 🔁 8. SEQUENCES
# =========================
SEQ_LENGTH = 50

def create_sequences(df, imp_df):
    X, y_rul, y_sensors = [], [], []

    for unit in df["unit"].unique():
        data = df[df["unit"] == unit]
        imp  = imp_df.loc[data.index]

        for i in range(len(data) - SEQ_LENGTH):
            X.append(data.iloc[i:i+SEQ_LENGTH][feature_cols].values)
            y_rul.append(data.iloc[i+SEQ_LENGTH]["RUL"])
            y_sensors.append(imp.iloc[i+SEQ_LENGTH].values)

    return np.array(X), np.array(y_rul), np.array(y_sensors)

X_train, y_train_rul, y_train_sensors = create_sequences(train_df, train_imp)
X_test, y_test_rul, y_test_sensors   = create_sequences(test_df, test_imp)

N_FEATURES = len(feature_cols)

# =========================
# 🤖 9. MODEL MULTI-OUTPUT
# =========================
inputs = Input(shape=(SEQ_LENGTH, N_FEATURES))

x = LSTM(128, return_sequences=True)(inputs)
x = Dropout(0.3)(x)

x = LSTM(64)(x)
x = Dropout(0.3)(x)

x = Dense(32, activation="relu")(x)

# 🎯 RUL
rul_output = Dense(1, name="rul")(x)

# 🔥 Importance capteurs
sensor_output = Dense(N_FEATURES, activation="softmax", name="sensors")(x)

model = Model(inputs=inputs, outputs=[rul_output, sensor_output])

model.compile(
    optimizer="adam",
    loss={
        "rul": "mae",
        "sensors": "mse"
    },
    loss_weights={
        "rul": 1.0,
        "sensors": 0.3
    }
)

# =========================
# 🏋️ 10. TRAINING
# =========================
early_stop = EarlyStopping(patience=7, restore_best_weights=True)

reduce_lr = ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=3,
    min_lr=1e-5
)

model.fit(
    X_train,
    {
        "rul": y_train_rul,
        "sensors": y_train_sensors
    },
    validation_data=(
        X_test,
        {
            "rul": y_test_rul,
            "sensors": y_test_sensors
        }
    ),
    epochs=50,
    batch_size=32,
    callbacks=[early_stop, reduce_lr]
)

# =========================
# 📊 11. EVALUATION
# =========================
rul_pred, sensor_pred = model.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test_rul, rul_pred))
print("RMSE:", rmse)

# =========================
# 💾 12. SAVE
# =========================
model.save("model.keras")

print("✅ Model saved")
print("✅ Scaler saved")
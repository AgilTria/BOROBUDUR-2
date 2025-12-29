import os
import json
import time
import uuid
import math
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
import tensorflow as tf
from tensorflow.keras import layers

# =====================
# PATHS (ABSOLUTE)
# =====================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "borobudur.csv")
ART_DIR = os.path.join(BASE_DIR, "artifacts")
JOBS_DIR = os.path.join(BASE_DIR, "jobs")
JOB_FILE = os.path.join(JOBS_DIR, "job_status.json")

os.makedirs(ART_DIR, exist_ok=True)
os.makedirs(JOBS_DIR, exist_ok=True)

# =====================
# CONFIG
# =====================
WINDOW = 12
TRAIN_ROWS = 48  # sesuai pola Colab lama: 48 bulan pertama train, sisanya test
TARGET = "total_visitor"


# =====================
# JSON SAFE UTIL
# =====================
def _safe_num(x):
    try:
        if x is None:
            return None
        x = float(x)
        if math.isfinite(x):
            return x
        return None
    except Exception:
        return None


def _sanitize(obj):
    if isinstance(obj, dict):
        return {k: _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize(v) for v in obj]
    if isinstance(obj, (int, float, np.floating)):
        return _safe_num(obj)
    return obj


def _atomic_write_json(path: str, data: dict):
    data = _sanitize(data)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, allow_nan=False)
    os.replace(tmp, path)


def write_job(status: str, message: str = "", job_id: str | None = None, **extra):
    payload = {
        "status": status,
        "message": message,
        "job_id": job_id or str(uuid.uuid4()),
        "updated_at": time.time(),
        **extra,
    }
    _atomic_write_json(JOB_FILE, payload)
    return payload


def read_job():
    if not os.path.exists(JOB_FILE):
        return {"status": "none"}
    try:
        with open(JOB_FILE, "r", encoding="utf-8") as f:
            txt = f.read().strip()
            if not txt:
                return {"status": "none"}
            return json.loads(txt)
    except Exception:
        return {"status": "none"}


# =====================
# DATA OPS
# =====================
def load_df() -> pd.DataFrame:
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Dataset tidak ditemukan: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)

    # pastikan kolom tahun/bulan ada
    if "tahun" not in df.columns or "bulan" not in df.columns:
        raise ValueError("CSV wajib punya kolom 'tahun' dan 'bulan'.")

    # target wajib ada
    if TARGET not in df.columns:
        raise ValueError(f"CSV wajib punya kolom '{TARGET}'.")

    df["date"] = pd.to_datetime(
        df["tahun"].astype(int).astype(str) + "-" + df["bulan"].astype(int).astype(str) + "-01",
        errors="coerce",
    )
    df = df.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)

    # target numeric
    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
    df = df.dropna(subset=[TARGET]).reset_index(drop=True)

    return df


def append_visitor_row(tahun: int, bulan: int, total_visitor: float):
    """
    Append data baru, tetap menjaga schema CSV yang mungkin punya banyak kolom.
    Kolom lain akan diisi None jika ada.
    """
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Dataset tidak ditemukan: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)
    cols = list(df.columns)

    row = {c: None for c in cols}
    row["tahun"] = int(tahun)
    row["bulan"] = int(bulan)
    row[TARGET] = float(total_visitor)

    df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    df.to_csv(DATA_PATH, index=False)


# =====================
# WINDOWING (UNIVARIATE)
# =====================
def create_window_univariate(y_scaled: np.ndarray, window_size: int = 12):
    """
    y_scaled shape: (N, 1)
    returns:
      X shape: (N-window, window, 1)
      y shape: (N-window, 1)
    """
    Xs, ys = [], []
    for i in range(len(y_scaled) - window_size):
        Xs.append(y_scaled[i : i + window_size])
        ys.append(y_scaled[i + window_size])
    return np.array(Xs), np.array(ys)


# =====================
# MODEL (UNIVARIATE LSTM)
# =====================
def build_model_univariate():
    model = tf.keras.Sequential(
        [
            layers.Input(shape=(WINDOW, 1)),
            layers.LSTM(64, return_sequences=True),
            layers.Dropout(0.2),
            layers.LSTM(64),
            layers.Dropout(0.2),
            layers.Dense(1),
        ]
    )
    model.compile(optimizer="adam", loss="mse", metrics=["mae"])
    return model


# =====================
# FORECAST (RECURSIVE) FOR ANY MONTH AHEAD
# =====================
def forecast_steps_ahead(
    model,
    scaler_y: MinMaxScaler,
    last_window_y: np.ndarray,
    steps: int,
):
    """
    last_window_y: shape (WINDOW, 1) in ORIGINAL scale (not scaled).
    returns list of predictions length=steps in ORIGINAL scale.
    """
    # scale initial window
    win_scaled = scaler_y.transform(last_window_y.astype("float32"))  # (WINDOW,1)

    preds = []
    for _ in range(steps):
        X_in = win_scaled.reshape(1, WINDOW, 1)
        y_pred_scaled = model.predict(X_in, verbose=0)  # (1,1)
        y_pred = float(scaler_y.inverse_transform(y_pred_scaled)[0][0])
        preds.append(y_pred)

        # slide window: append predicted (scaled)
        win_scaled = np.vstack([win_scaled[1:], y_pred_scaled.reshape(1, 1)])

    return preds


def months_diff(last_date: pd.Timestamp, target_date: pd.Timestamp) -> int:
    """berapa bulan dari last_date ke target_date, minimal 1 untuk next month."""
    return (target_date.year - last_date.year) * 12 + (target_date.month - last_date.month)


# =====================
# TRAIN + SAVE
# =====================
def train_and_save(job_id: str | None = None):
    job_id = job_id or str(uuid.uuid4())
    write_job("running", "Training started", job_id=job_id)

    try:
        df = load_df()
    except Exception as e:
        write_job("failed", f"Load data failed: {e}", job_id=job_id)
        return

    if len(df) < TRAIN_ROWS + WINDOW + 1:
        write_job(
            "failed",
            f"Data kurang. rows={len(df)} butuh >= {TRAIN_ROWS + WINDOW + 1}",
            job_id=job_id,
        )
        return

    # split time-aware: train 48 pertama, test sisanya
    y = df[[TARGET]].values.astype("float32")
    y_train_raw = y[:TRAIN_ROWS]
    y_test_raw = y[TRAIN_ROWS:]

    scaler_y = MinMaxScaler()
    y_train = scaler_y.fit_transform(y_train_raw)
    y_test = scaler_y.transform(y_test_raw)

    X_train_seq, y_train_seq = create_window_univariate(y_train, WINDOW)
    X_test_seq, y_test_seq = create_window_univariate(y_test, WINDOW)

    model = build_model_univariate()
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=7, min_lr=1e-6),
    ]

    try:
        model.fit(
            X_train_seq,
            y_train_seq,
            validation_split=0.2,
            epochs=200,
            batch_size=8,
            verbose=0,
            callbacks=callbacks,
        )
    except Exception as e:
        write_job("failed", f"Training failed: {e}", job_id=job_id)
        return

    # evaluate
    try:
        test_loss, test_mae_scaled = model.evaluate(X_test_seq, y_test_seq, verbose=0)

        y_pred_scaled = model.predict(X_test_seq, verbose=0)
        y_pred = scaler_y.inverse_transform(y_pred_scaled)
        y_true = scaler_y.inverse_transform(y_test_seq)

        mae = float(mean_absolute_error(y_true, y_pred))
        rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))

        # MAPE aman (option B): abaikan y_true=0
        yt = y_true.reshape(-1)
        yp = y_pred.reshape(-1)
        eps = 1e-6
        mask = np.abs(yt) > eps
        mape = float(np.mean(np.abs((yt[mask] - yp[mask]) / yt[mask])) * 100.0) if mask.any() else 0.0

        smape = float(np.mean(2.0 * np.abs(yp - yt) / (np.abs(yp) + np.abs(yt) + eps)) * 100.0)

    except Exception as e:
        write_job("failed", f"Evaluation failed: {e}", job_id=job_id)
        return

    # next month forecast (1 step) dari window terakhir seluruh data
    try:
        last_window = df[[TARGET]].tail(WINDOW).values.astype("float32")  # original scale
        next_pred = forecast_steps_ahead(model, scaler_y, last_window, steps=1)[0]
    except Exception:
        next_pred = None

    # save artifacts
    try:
        model.save(os.path.join(ART_DIR, "model.keras"))
        joblib.dump(scaler_y, os.path.join(ART_DIR, "y_scaler.pkl"))

        metrics = {
            "test_mse_scaled": float(test_loss),
            "test_mae_scaled": float(test_mae_scaled),
            "mae": mae,
            "rmse": rmse,
            "mape": mape,
            "smape": smape,
            "train_rows": int(TRAIN_ROWS),
            "test_rows": int(len(df) - TRAIN_ROWS),
            "window": int(WINDOW),
            "n_rows": int(len(df)),
        }

        latest_prediction = {
            "predicted_total_visitor_next_month": next_pred,
            "last_date_in_data": str(df["date"].iloc[-1].date()),
        }

        _atomic_write_json(os.path.join(ART_DIR, "metrics.json"), metrics)
        _atomic_write_json(os.path.join(ART_DIR, "latest_prediction.json"), latest_prediction)

        write_job(
            "done",
            "Training finished",
            job_id=job_id,
            metrics=metrics,
            latest_prediction=latest_prediction,
        )
    except Exception as e:
        write_job("failed", f"Saving artifacts failed: {e}", job_id=job_id)
        return

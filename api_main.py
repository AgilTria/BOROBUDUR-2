import os
import uuid
import json
import numpy as np
import pandas as pd
import joblib
import tensorflow as tf
from fastapi import FastAPI, BackgroundTasks, HTTPException
from pydantic import BaseModel, Field

from trainer import (
    DATA_PATH,
    ART_DIR,
    append_visitor_row,
    train_and_save,
    read_job,
    load_df,
    forecast_steps_ahead,
    months_diff,
    WINDOW,
    TARGET,
)

app = FastAPI(title="Borobudur Forecast API (Univariate LSTM)")


class NewVisitorData(BaseModel):
    tahun: int = Field(..., ge=2000, le=2100)
    bulan: int = Field(..., ge=1, le=12)
    total_visitor: float = Field(..., ge=0)


@app.get("/health")
def health():
    return {"ok": True}


@app.get("/job")
def job_status():
    return read_job()


@app.get("/data")
def get_data(limit: int = 5000):
    try:
        df = pd.read_csv(DATA_PATH)

        if "tahun" not in df.columns or "bulan" not in df.columns:
            raise HTTPException(status_code=400, detail={"error": "Missing columns tahun/bulan", "columns": list(df.columns)})

        df["date"] = pd.to_datetime(
            df["tahun"].astype(int).astype(str) + "-" + df["bulan"].astype(int).astype(str) + "-01",
            errors="coerce",
        )
        df = df.dropna(subset=["date"]).sort_values("date").tail(limit)

        # JSON safe
        df = df.replace([np.inf, -np.inf], np.nan)
        df = df.where(pd.notnull(df), None)

        return df.to_dict(orient="records")

    except FileNotFoundError:
        raise HTTPException(status_code=404, detail={"error": "CSV not found", "data_path": DATA_PATH})
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail={"error": str(e), "data_path": DATA_PATH})


@app.post("/add_and_retrain")
def add_and_retrain(payload: NewVisitorData, background: BackgroundTasks):
    append_visitor_row(payload.tahun, payload.bulan, payload.total_visitor)

    job_id = str(uuid.uuid4())
    background.add_task(train_and_save, job_id)

    return {"job_id": job_id, "status": "queued", "message": "Data added. Training triggered automatically."}


@app.post("/retrain")
def retrain(background: BackgroundTasks):
    job_id = str(uuid.uuid4())
    background.add_task(train_and_save, job_id)
    return {"job_id": job_id, "status": "queued", "message": "Training triggered."}


@app.get("/forecast_by_month")
def forecast_by_month(month: str):
    """
    User hanya input bulan (YYYY-MM-01).
    Forecast dihitung dari model yang sudah ada, secara recursive dari data terakhir.
    """
    model_path = os.path.join(ART_DIR, "model.keras")
    scaler_path = os.path.join(ART_DIR, "y_scaler.pkl")

    if not os.path.exists(model_path) or not os.path.exists(scaler_path):
        raise HTTPException(status_code=404, detail={"error": "Model/scaler belum ada. Jalankan training dulu."})

    # parse target month
    try:
        target_date = pd.to_datetime(month).replace(day=1)
    except Exception:
        raise HTTPException(status_code=400, detail={"error": "Format month harus YYYY-MM-01"})

    df = load_df()
    last_date = pd.to_datetime(df["date"].iloc[-1]).replace(day=1)

    step = months_diff(last_date, target_date)
    if step <= 0:
        raise HTTPException(
            status_code=400,
            detail={"error": "Bulan target harus setelah bulan terakhir di data", "last_date_in_data": str(last_date.date())},
        )

    if len(df) < WINDOW:
        raise HTTPException(status_code=400, detail={"error": f"Data kurang untuk window={WINDOW}"})

    model = tf.keras.models.load_model(model_path)
    scaler_y = joblib.load(scaler_path)

    last_window = df[[TARGET]].tail(WINDOW).values.astype("float32")
    preds = forecast_steps_ahead(model, scaler_y, last_window, steps=step)
    pred_value = float(preds[-1])

    return {
        "forecast_month": str(target_date.date()),
        "predicted_total_visitor": pred_value,
        "steps_ahead": int(step),
        "based_on_last_data": str(last_date.date()),
    }


@app.get("/forecast_horizon")
def forecast_horizon(h: int = 12):
    """
    Forecast beberapa bulan ke depan (mis. 12) menggunakan recursive forecasting.
    """
    model_path = os.path.join(ART_DIR, "model.keras")
    scaler_path = os.path.join(ART_DIR, "y_scaler.pkl")

    if not os.path.exists(model_path) or not os.path.exists(scaler_path):
        raise HTTPException(status_code=404, detail={"error": "Model/scaler belum ada. Jalankan training dulu."})

    if h < 1 or h > 60:
        raise HTTPException(status_code=400, detail={"error": "h harus 1..60"})

    df = load_df()
    last_date = pd.to_datetime(df["date"].iloc[-1]).replace(day=1)

    model = tf.keras.models.load_model(model_path)
    scaler_y = joblib.load(scaler_path)

    last_window = df[[TARGET]].tail(WINDOW).values.astype("float32")
    preds = forecast_steps_ahead(model, scaler_y, last_window, steps=h)

    series = []
    for i, p in enumerate(preds, start=1):
        d = (last_date + pd.DateOffset(months=i)).replace(day=1)
        series.append({"date": str(d.date()), "forecast": float(p)})

    return {"horizon": int(h), "last_date_in_data": str(last_date.date()), "series": series}

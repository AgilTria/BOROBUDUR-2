import os
import requests
import pandas as pd
import streamlit as st

API_BASE = os.getenv("API_BASE", "http://127.0.0.1:8000")

st.set_page_config(page_title="Borobudur Forecast (Univariate LSTM)", layout="wide")


def api_get(path: str, params=None):
    r = requests.get(f"{API_BASE}{path}", params=params, timeout=30)
    r.raise_for_status()
    return r.json()


def api_post(path: str, payload=None):
    r = requests.post(f"{API_BASE}{path}", json=payload, timeout=60)
    r.raise_for_status()
    return r.json()


@st.cache_data(ttl=30)
def load_data():
    rows = api_get("/data?limit=5000")
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date")
    return df


def compute_kpis_all_years(df: pd.DataFrame):
    if df is None or df.empty:
        return None
    if "total_visitor" not in df.columns:
        return None

    total_all = float(pd.to_numeric(df["total_visitor"], errors="coerce").fillna(0).sum())
    avg_month = float(pd.to_numeric(df["total_visitor"], errors="coerce").dropna().mean())
    s = df.copy()
    s["month"] = s["date"].dt.month
    season = s.groupby("month")["total_visitor"].mean()
    peak_month = int(season.idxmax()) if len(season) else None

    return {"total_all_years": total_all, "avg_monthly": avg_month, "peak_month_num": peak_month}


# session state
if "df" not in st.session_state:
    st.session_state.df = None
if "job" not in st.session_state:
    st.session_state.job = None

st.title("🛕 Borobudur Tourism Demand Forecasting (Univariate LSTM)")
st.caption("Model hanya menggunakan histori total pengunjung (total_visitor).")
st.divider()

# job (metrics + next forecast)
try:
    job = api_get("/job")
except Exception:
    job = {"status": "none"}

metrics = (job or {}).get("metrics", {})
latest_pred = (job or {}).get("latest_prediction", {})

df = st.session_state.df
kpi = compute_kpis_all_years(df) if df is not None else None

c1, c2, c3, c4 = st.columns(4)

if kpi:
    c1.metric("Total Visitors (All Years)", f"{kpi['total_all_years']:,.0f}")
    c2.metric("Avg Monthly (All Years)", f"{kpi['avg_monthly']:,.0f}")
    month_names = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
    peak_text = month_names[kpi["peak_month_num"] - 1] if kpi["peak_month_num"] else "-"
    c4.metric("Peak Season", peak_text)
else:
    c1.metric("Total Visitors (All Years)", "Klik Load Data")
    c2.metric("Avg Monthly (All Years)", "Klik Load Data")
    c4.metric("Peak Season", "Klik Load Data")

c3.metric("Next Month Forecast", f"{latest_pred.get('predicted_total_visitor_next_month', 0):,.0f}")

tabs = st.tabs(["📊 Forecast", "📈 Trends", "⚙️ Training & Data"])

# ---------------------------
# TAB 1: Forecast
# ---------------------------
with tabs[0]:
    st.subheader("Model Performance")
    if metrics:
        a, b, c = st.columns(3)
        a.metric("MAE", f"{metrics.get('mae', 0):,.0f}")
        b.metric("RMSE", f"{metrics.get('rmse', 0):,.0f}")
        c.metric("MAPE", f"{metrics.get('mape', 0):.2f}%")
        st.metric("SMAPE", f"{metrics.get('smape', 0):.2f}%")
        st.caption(
            f"Train rows: {metrics.get('train_rows')} | Test rows: {metrics.get('test_rows')} | "
            f"Window: {metrics.get('window')} | Total rows: {metrics.get('n_rows')}"
        )
    else:
        st.info("Belum ada training selesai. Klik Retrain di tab Training.")

    st.subheader("Forecast by Month (user hanya pilih bulan)")
    colA, colB = st.columns([2, 1])
    with colA:
        target_month = st.date_input("Pilih bulan forecast", value=pd.to_datetime("2024-06-01"))
    with colB:
        run_single = st.button("🔮 Forecast Bulan Ini")

    if run_single:
        try:
            out = api_get("/forecast_by_month", params={"month": str(pd.to_datetime(target_month).date())})
            st.success(f"Forecast untuk {out['forecast_month']} (steps_ahead={out['steps_ahead']})")
            st.metric("Predicted Total Visitor", f"{out['predicted_total_visitor']:,.0f}")
            st.caption(f"Berdasarkan data terakhir: {out['based_on_last_data']}")
        except Exception as e:
            st.error(f"Gagal forecast: {e}")

    st.subheader("Forecast Horizon (grafik)")
    h = st.slider("Horizon (bulan ke depan)", min_value=1, max_value=24, value=12)
    if st.button("📅 Generate Forecast Horizon"):
        try:
            out = api_get("/forecast_horizon", params={"h": int(h)})
            series = out.get("series", [])
            if series:
                fdf = pd.DataFrame(series)
                fdf["date"] = pd.to_datetime(fdf["date"])
                fdf = fdf.set_index("date")
                st.line_chart(fdf[["forecast"]])
                st.dataframe(fdf.reset_index(), use_container_width=True)
            else:
                st.warning("Forecast kosong.")
        except Exception as e:
            st.error(f"Gagal forecast horizon: {e}")

# ---------------------------
# TAB 2: Trends
# ---------------------------
with tabs[1]:
    st.subheader("Monthly Trends (Real Data)")
    if st.session_state.df is None:
        st.info("Klik Load Data di tab Training & Data.")
    else:
        df = st.session_state.df
        if df.empty:
            st.warning("Data kosong.")
        else:
            if "total_visitor" in df.columns:
                st.line_chart(df.set_index("date")[["total_visitor"]])
                tmp = df[["date", "total_visitor"]].copy()
                tmp["mom_growth_pct"] = pd.to_numeric(tmp["total_visitor"], errors="coerce").pct_change() * 100
                tmp = tmp.dropna().set_index("date")
                st.bar_chart(tmp[["mom_growth_pct"]])

# ---------------------------
# TAB 3: Training & Data
# ---------------------------
with tabs[2]:
    st.subheader("Load Dataset")
    if st.button("🔄 Load / Refresh Data"):
        with st.spinner("Loading data..."):
            try:
                st.session_state.df = load_data()
                st.success("Data loaded.")
            except Exception as e:
                st.session_state.df = pd.DataFrame()
                st.error(f"Gagal load data: {e}")

    st.divider()

    st.subheader("Trigger Retrain (tanpa input data)")
    if st.button("🧠 Retrain Model"):
        try:
            out = api_post("/retrain")
            st.success(f"Training triggered. job_id={out.get('job_id')}")
        except Exception as e:
            st.error(f"Gagal trigger training: {e}")

    if st.button("🔄 Refresh Status"):
        try:
            st.session_state.job = api_get("/job")
        except Exception as e:
            st.session_state.job = {"status": "error", "message": str(e)}

    if st.session_state.job:
        st.json(st.session_state.job)

    st.divider()

    st.subheader("Tambah Data Baru (opsional) + Retrain otomatis")
    with st.form("add_data_form"):
        c1, c2, c3 = st.columns(3)
        tahun = c1.number_input("Tahun", 2000, 2100, 2024)
        bulan = c2.number_input("Bulan", 1, 12, 1)
        total_visitor = c3.number_input("Total Visitor", min_value=0.0, value=0.0)
        submit = st.form_submit_button("➕ Add + Retrain")

    if submit:
        try:
            out = api_post("/add_and_retrain", {"tahun": int(tahun), "bulan": int(bulan), "total_visitor": float(total_visitor)})
            st.success(f"Data added & retrain queued. job_id={out.get('job_id')}")
            load_data.clear()
            st.session_state.df = None
        except Exception as e:
            st.error(f"Gagal add data: {e}")

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, PolynomialFeatures
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ---------------------------------------------------------------------------
# PAGE CONFIG & MODERN LOGISTICS THEME
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Dynamic Freight & Last-Mile ETA Predictor",
    page_icon="🚚",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .stApp {
        background: linear-gradient(180deg, #F8FAFC 0%, #F1F5F9 100%);
    }

    /* Top Hero Banner */
    .hero-banner {
        background: linear-gradient(120deg, #0F172A 0%, #1E293B 55%, #0F766E 100%);
        color: #FFFFFF;
        padding: 1.8rem 2.1rem;
        border-radius: 16px;
        margin-bottom: 1.3rem;
        box-shadow: 0 12px 28px -12px rgba(15, 23, 42, 0.45);
        border: 1px solid rgba(255, 255, 255, 0.08);
    }
    .hero-tag {
        display: inline-block;
        background: rgba(20, 184, 166, 0.22);
        color: #5EEAD4;
        border: 1px solid rgba(94, 234, 212, 0.35);
        padding: 0.22rem 0.7rem;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 600;
        letter-spacing: 0.04em;
        text-transform: uppercase;
        margin-bottom: 0.65rem;
    }
    .hero-title {
        font-size: 2.05rem;
        font-weight: 800;
        line-height: 1.18;
        margin: 0 0 0.45rem 0;
        letter-spacing: -0.02em;
    }
    .hero-subtitle {
        font-size: 0.98rem;
        color: #CBD5E1;
        margin: 0;
        max-width: 820px;
    }

    /* Glassy / Elevated KPI Cards */
    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 1.15rem 1.25rem;
        box-shadow: 0 4px 14px -6px rgba(15, 23, 42, 0.08);
        transition: transform 0.15s ease, box-shadow 0.15s ease;
    }
    .kpi-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 10px 22px -10px rgba(15, 23, 42, 0.14);
    }
    .kpi-label {
        font-size: 0.78rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #64748B;
        margin-bottom: 0.35rem;
    }
    .kpi-value {
        font-size: 1.65rem;
        font-weight: 800;
        color: #0F172A;
        line-height: 1.15;
    }
    .kpi-sub {
        font-size: 0.8rem;
        color: #0D9488;
        font-weight: 600;
        margin-top: 0.35rem;
    }

    /* Section Panel */
    .panel-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 1.25rem 1.4rem;
        box-shadow: 0 4px 14px -8px rgba(15, 23, 42, 0.08);
        margin-bottom: 1rem;
    }

    /* Styled Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background: #E2E8F0;
        padding: 6px;
        border-radius: 12px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 40px;
        border-radius: 8px;
        padding: 0 16px;
        font-weight: 600;
        color: #334155;
    }
    .stTabs [aria-selected="true"] {
        background: #FFFFFF !important;
        color: #0F172A !important;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.08);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

RANDOM_STATE = 42
TARGET_COL = "Time_taken(min)"


# ---------------------------------------------------------------------------
# FEATURE ENGINEERING & DATA GENERATION HELPERS
# ---------------------------------------------------------------------------
def haversine_km(lat1, lon1, lat2, lon2):
    radius = 6371.0
    lat1, lon1, lat2, lon2 = [
        np.radians(pd.to_numeric(s, errors="coerce")) for s in (lat1, lon1, lat2, lon2)
    ]
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    return 2 * radius * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def time_to_minutes(series):
    parsed = pd.to_datetime(series.astype(str).str.strip(), format="%H:%M:%S", errors="coerce")
    missing = parsed.isna()
    if missing.any():
        parsed2 = pd.to_datetime(series.astype(str).str.strip(), format="%H:%M", errors="coerce")
        parsed.loc[missing] = parsed2.loc[missing]
    return parsed.dt.hour * 60 + parsed.dt.minute


def engineer_features(frame: pd.DataFrame) -> pd.DataFrame:
    df = frame.copy()

    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].astype(str).str.strip()
        df[col] = df[col].replace(
            {
                "nan": np.nan,
                "NaN": np.nan,
                "": np.nan,
                "conditions NaN": np.nan,
                "NaN ": np.nan,
            }
        )

    num_candidates = [
        "Delivery_person_Age",
        "Delivery_person_Ratings",
        "Vehicle_condition",
        "multiple_deliveries",
        "Restaurant_latitude",
        "Restaurant_longitude",
        "Delivery_location_latitude",
        "Delivery_location_longitude",
        "route_distance_km",
    ]
    for col in num_candidates:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if "Delivery_person_Ratings" in df.columns:
        df.loc[df["Delivery_person_Ratings"] > 5.0, "Delivery_person_Ratings"] = np.nan

    coord_cols = [
        "Restaurant_latitude",
        "Restaurant_longitude",
        "Delivery_location_latitude",
        "Delivery_location_longitude",
    ]
    if all(c in df.columns for c in coord_cols):
        r_lat = df["Restaurant_latitude"].abs()
        r_lon = df["Restaurant_longitude"].abs()
        d_lat = df["Delivery_location_latitude"].abs()
        d_lon = df["Delivery_location_longitude"].abs()
        invalid = (r_lat < 1.0) | (r_lon < 1.0) | (d_lat < 1.0) | (d_lon < 1.0)
        dist = haversine_km(r_lat, r_lon, d_lat, d_lon).where(~invalid, np.nan)
        df["route_distance_km"] = dist.where(dist <= 100.0, np.nan)
        df = df.drop(columns=coord_cols)

    if "Weatherconditions" in df.columns:
        adverse = {"Stormy", "Sandstorms", "Windy", "Fog", "Cloudy"}
        df["adverse_weather_flag"] = df["Weatherconditions"].isin(adverse).astype(float)

    if "Road_traffic_density" in df.columns:
        congestion_map = {"Low": 1.0, "Medium": 2.0, "High": 3.0, "Jam": 4.0}
        df["traffic_congestion_score"] = df["Road_traffic_density"].map(congestion_map)

    if "Order_Date" in df.columns:
        dt = pd.to_datetime(df["Order_Date"], format="%d-%m-%Y", errors="coerce")
        df["order_day"] = dt.dt.day
        df["order_month"] = dt.dt.month
        df["order_weekday"] = dt.dt.dayofweek
        df["is_weekend"] = (df["order_weekday"] >= 5).astype(float)
        df = df.drop(columns=["Order_Date"])

    if "Time_Orderd" in df.columns:
        df["order_time_minutes"] = time_to_minutes(df["Time_Orderd"])
        df["order_hour"] = df["order_time_minutes"] // 60
        df = df.drop(columns=["Time_Orderd"])

    if "Time_Order_picked" in df.columns:
        df["pickup_time_minutes"] = time_to_minutes(df["Time_Order_picked"])
        df["pickup_hour"] = df["pickup_time_minutes"] // 60
        df = df.drop(columns=["Time_Order_picked"])

    if {"order_time_minutes", "pickup_time_minutes"}.issubset(df.columns):
        wait = df["pickup_time_minutes"] - df["order_time_minutes"]
        wait = wait.where(wait >= 0, wait + 24 * 60)
        df["dispatch_pickup_wait_min"] = wait.where(wait <= 240, np.nan)

    drop_cols = [c for c in ["ID", "Delivery_person_ID", TARGET_COL] if c in df.columns]
    df = df.drop(columns=drop_cols).replace([np.inf, -np.inf], np.nan)
    return df


def extract_target(df: pd.DataFrame) -> pd.Series:
    return pd.to_numeric(
        df[TARGET_COL].astype(str).str.extract(r"([-+]?\d*\.?\d+)")[0],
        errors="coerce",
    )


def generate_demo_dataset(n_samples: int = 2500) -> pd.DataFrame:
    rng = np.random.default_rng(RANDOM_STATE)
    weather_opts = ["Sunny", "Cloudy", "Windy", "Fog", "Stormy", "Sandstorms"]
    traffic_opts = ["Low", "Medium", "High", "Jam"]
    vehicle_opts = ["motorcycle", "scooter", "electric_scooter"]
    city_opts = ["Metropolitian", "Urban", "Semi-Urban"]
    order_opts = ["Snack", "Meal", "Drinks", "Buffet"]

    ages = rng.integers(20, 40, size=n_samples)
    ratings = np.round(np.clip(rng.normal(4.65, 0.32, size=n_samples), 3.2, 5.0), 1)
    weather = rng.choice(weather_opts, size=n_samples, p=[0.25, 0.2, 0.15, 0.15, 0.13, 0.12])
    traffic = rng.choice(traffic_opts, size=n_samples, p=[0.32, 0.26, 0.14, 0.28])
    vehicle_cond = rng.choice([0, 1, 2], size=n_samples, p=[0.2, 0.4, 0.4])
    type_order = rng.choice(order_opts, size=n_samples)
    type_vehicle = rng.choice(vehicle_opts, size=n_samples, p=[0.55, 0.35, 0.10])
    multi_del = rng.choice([0, 1, 2, 3], size=n_samples, p=[0.30, 0.58, 0.10, 0.02])
    festival = rng.choice(["No", "Yes"], size=n_samples, p=[0.96, 0.04])
    city = rng.choice(city_opts, size=n_samples, p=[0.74, 0.24, 0.02])

    r_lat = rng.uniform(12.90, 13.05, size=n_samples)
    r_lon = rng.uniform(77.55, 77.70, size=n_samples)
    d_lat = r_lat + rng.uniform(0.01, 0.14, size=n_samples)
    d_lon = r_lon + rng.uniform(0.01, 0.14, size=n_samples)

    dist_km = haversine_km(r_lat, r_lon, d_lat, d_lon)
    order_hr = rng.integers(8, 24, size=n_samples)
    order_min = rng.choice([0, 10, 15, 20, 30, 40, 45, 50], size=n_samples)
    prep_wait = rng.choice([5, 10, 15], size=n_samples)

    time_orderd = [f"{h:02d}:{m:02d}:00" for h, m in zip(order_hr, order_min)]
    pickup_total = order_hr * 60 + order_min + prep_wait
    time_picked = [f"{(t // 60) % 24:02d}:{t % 60:02d}:00" for t in pickup_total]
    dates = [f"{d:02d}-03-2026" for d in rng.integers(1, 29, size=n_samples)]

    traffic_penalty = pd.Series(traffic).map({"Low": 0.0, "Medium": 3.5, "High": 7.5, "Jam": 12.0}).values
    weather_penalty = pd.Series(weather).map(
        {"Sunny": 0.0, "Cloudy": 1.5, "Windy": 2.5, "Fog": 4.0, "Stormy": 6.0, "Sandstorms": 5.5}
    ).values
    fest_penalty = np.where(festival == "Yes", 7.0, 0.0)
    age_effect = np.where(ages >= 30, 2.5, 0.0)
    rating_effect = (4.8 - ratings) * 5.0
    eta = (
        11.0
        + 1.15 * dist_km
        + 0.035 * (dist_km ** 2)
        + traffic_penalty
        + weather_penalty
        + fest_penalty
        + age_effect
        + rating_effect
        + 3.2 * multi_del
        - 1.5 * vehicle_cond
        + rng.normal(0, 2.4, size=n_samples)
    )
    eta_int = np.clip(np.round(eta), 10, 58).astype(int)

    return pd.DataFrame(
        {
            "ID": [f"0x{1000 + i:04x}" for i in range(n_samples)],
            "Delivery_person_ID": [f"INDORES{rng.integers(1, 20):02d}DEL0{rng.integers(1, 4)}" for _ in range(n_samples)],
            "Delivery_person_Age": ages,
            "Delivery_person_Ratings": ratings,
            "Restaurant_latitude": np.round(r_lat, 6),
            "Restaurant_longitude": np.round(r_lon, 6),
            "Delivery_location_latitude": np.round(d_lat, 6),
            "Delivery_location_longitude": np.round(d_lon, 6),
            "Order_Date": dates,
            "Time_Orderd": time_orderd,
            "Time_Order_picked": time_picked,
            "Weatherconditions": weather,
            "Road_traffic_density": traffic,
            "Vehicle_condition": vehicle_cond,
            "Type_of_order": type_order,
            "Type_of_vehicle": type_vehicle,
            "multiple_deliveries": multi_del,
            "Festival": festival,
            "City": city,
            TARGET_COL: [f"(min) {v}" for v in eta_int],
        }
    )


# ---------------------------------------------------------------------------
# MODEL TRAINING PIPELINE (CACHED FOR INSTANT INTERACTIVITY)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Training & benchmarking regression pipelines...")
def train_and_evaluate(raw_df: pd.DataFrame):
    y_all = extract_target(raw_df)
    X_all = engineer_features(raw_df)

    valid_mask = y_all.notna()
    X_clean = X_all.loc[valid_mask].reset_index(drop=True)
    y_clean = y_all.loc[valid_mask].reset_index(drop=True)

    X_train, X_val, y_train, y_val = train_test_split(
        X_clean, y_clean, test_size=0.2, random_state=RANDOM_STATE
    )

    num_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = X_train.select_dtypes(exclude=[np.number]).columns.tolist()

    def build_pipe(estimator, poly_degree=1):
        num_steps = [("imputer", SimpleImputer(strategy="median"))]
        if poly_degree > 1:
            num_steps.append(("poly", PolynomialFeatures(degree=poly_degree, include_bias=False)))
        num_steps.append(("scaler", StandardScaler()))

        cat_steps = [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
        prep = ColumnTransformer(
            transformers=[
                ("num", Pipeline(num_steps), num_cols),
                ("cat", Pipeline(cat_steps), cat_cols),
            ]
        )
        return Pipeline([("preprocessor", prep), ("model", estimator)])

    candidates = {
        "Linear Regression (Baseline)": build_pipe(LinearRegression(), poly_degree=1),
        "Ridge Regression (L2)": build_pipe(Ridge(alpha=1.0, random_state=RANDOM_STATE), poly_degree=1),
        "Lasso Regression (L1)": build_pipe(Lasso(alpha=0.05, random_state=RANDOM_STATE, max_iter=5000), poly_degree=1),
        "Polynomial Ridge (Deg 2)": build_pipe(Ridge(alpha=10.0, random_state=RANDOM_STATE), poly_degree=2),
        "Polynomial Lasso (Deg 2)": build_pipe(Lasso(alpha=0.05, random_state=RANDOM_STATE, max_iter=5000), poly_degree=2),
    }

    metrics = []
    fitted = {}
    for name, pipe in candidates.items():
        pipe.fit(X_train, y_train)
        fitted[name] = pipe
        preds = pipe.predict(X_val)
        metrics.append(
            {
                "Model": name,
                "RMSE (min)": round(float(np.sqrt(mean_squared_error(y_val, preds))), 3),
                "MAE (min)": round(float(mean_absolute_error(y_val, preds)), 3),
                "R² Score": round(float(r2_score(y_val, preds)), 4),
            }
        )

    metrics_df = pd.DataFrame(metrics).sort_values("RMSE (min)").reset_index(drop=True)
    best_name = metrics_df.loc[0, "Model"]
    best_pipe = fitted[best_name]
    val_preds = best_pipe.predict(X_val)

    return {
        "X_clean": X_clean,
        "y_clean": y_clean,
        "X_val": X_val,
        "y_val": y_val,
        "val_preds": val_preds,
        "metrics_df": metrics_df,
        "fitted": fitted,
        "best_name": best_name,
        "best_pipe": best_pipe,
        "feature_columns": X_clean.columns.tolist(),
    }


# ---------------------------------------------------------------------------
# SIDEBAR CONTROLS
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🎛️ Dispatch Controls")
    st.caption("Project 1 • Logistics & Supply Chain AI")

    data_mode = st.radio(
        "Dataset Source",
        ["Built-in Logistics Demo Data", "Upload train.csv"],
        help="Use the built-in dataset for instant presentation or upload your own train.csv.",
    )

    uploaded_train = None
    if data_mode == "Upload train.csv":
        uploaded_train = st.file_uploader("Upload train.csv", type=["csv"])

    late_sla_min = st.slider(
        "Late-Delivery SLA Threshold (min)",
        min_value=20,
        max_value=50,
        value=35,
        step=1,
        help="Deliveries predicted above this threshold are flagged as high SLA breach risk.",
    )

    st.divider()
    st.markdown("**Syllabus Mapping**")
    st.markdown("""- Multiple & Polynomial Regression
- Ridge (L2) & Lasso (L1) Regularization
- Scikit-learn Pipelines & Preprocessors
- Residual Diagnostics & SLA Risk Audit""")


# Load Data
if data_mode == "Upload train.csv" and uploaded_train is not None:
    raw_df = pd.read_csv(uploaded_train)
    if TARGET_COL not in raw_df.columns:
        st.error(f"Uploaded file must contain the target column `{TARGET_COL}`.")
        st.stop()
    data_badge = f"Custom Dataset ({len(raw_df):,} records)"
else:
    raw_df = generate_demo_dataset(2500)
    data_badge = "Benchmark Logistics Dataset (2,500 records)"

artifacts = train_and_evaluate(raw_df)
metrics_df = artifacts["metrics_df"]
best_name = artifacts["best_name"]
best_pipe = artifacts["best_pipe"]

# ---------------------------------------------------------------------------
# HERO BANNER & STYLED KPI CARDS
# ---------------------------------------------------------------------------
st.markdown(
    f"""
    <div class="hero-banner">
        <div class="hero-tag">Logistics & Supply Chain Intelligence • Live Prototype</div>
        <h1 class="hero-title">🚚 Dynamic Freight &amp; Last-Mile Delivery ETA Predictor</h1>
        <p class="hero-subtitle">
            Real-time transit time forecasting, late-delivery SLA risk scoring, and regularized regression benchmarking —
            <strong>{data_badge}</strong>
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

k1, k2, k3, k4 = st.columns(4)
with k1:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">Champion Pipeline</div>
            <div class="kpi-value" style="font-size: 1.25rem;">{best_name.replace(" (Deg 2)", "")}</div>
            <div class="kpi-sub">Lowest Validation RMSE</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with k2:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">Validation RMSE</div>
            <div class="kpi-value">{metrics_df.loc[0, 'RMSE (min)']:.2f} <span style="font-size:1rem;font-weight:600;color:#64748B;">min</span></div>
            <div class="kpi-sub">Root Mean Squared Error</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with k3:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">Validation MAE</div>
            <div class="kpi-value">{metrics_df.loc[0, 'MAE (min)']:.2f} <span style="font-size:1rem;font-weight:600;color:#64748B;">min</span></div>
            <div class="kpi-sub">Mean Absolute Error</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with k4:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">Explained Variance</div>
            <div class="kpi-value">{metrics_df.loc[0, 'R² Score']:.3f}</div>
            <div class="kpi-sub">R² Determination Score</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("<br>", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# MAIN NAVIGATION TABS
# ---------------------------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs(
    [
        "🎯 Live Dispatch ETA Simulator",
        "📊 Model Benchmarks & Residual Audit",
        "📦 Batch Test Set Scoring",
        "🔍 Operational Data Explorer",
    ]
)

# === TAB 1: LIVE INTERACTIVE SIMULATOR ===
with tab1:
    st.markdown('<div class="panel-card">', unsafe_allow_html=True)
    st.subheader("Simulate Real-Time Dispatch & Route Conditions")
    st.caption("Tune route distance, hub congestion, weather flags, and courier parameters to forecast ETA and late-delivery SLA risk.")

    col_a, col_b, col_c = st.columns(3)

    with col_a:
        sim_distance = st.slider("Route Distance (km)", 0.5, 35.0, 8.5, 0.5)
        sim_traffic = st.selectbox("Road / Hub Traffic Density", ["Low", "Medium", "High", "Jam"], index=1)
        sim_weather = st.selectbox("Weather Conditions", ["Sunny", "Cloudy", "Windy", "Fog", "Stormy", "Sandstorms"], index=0)

    with col_b:
        sim_age = st.slider("Courier Age (years)", 18, 55, 28, 1)
        sim_rating = st.slider("Courier Rating (1.0 - 5.0)", 2.5, 5.0, 4.7, 0.1)
        sim_vehicle = st.selectbox("Vehicle Type", ["motorcycle", "scooter", "electric_scooter"], index=0)

    with col_c:
        sim_multi = st.selectbox("Active Batch Deliveries", [0, 1, 2, 3], index=1)
        sim_prep_wait = st.slider("Dispatch / Prep Wait (min)", 0, 45, 10, 1)
        sim_festival = st.selectbox("Festival / Peak Surge Day", ["No", "Yes"], index=0)

    selected_model_name = st.selectbox(
        "Active Regression Pipeline",
        metrics_df["Model"].tolist(),
        index=0,
    )
    st.markdown("</div>", unsafe_allow_html=True)

    active_model = artifacts["fitted"][selected_model_name]

    adverse_flag = 1.0 if sim_weather in {"Stormy", "Sandstorms", "Windy", "Fog", "Cloudy"} else 0.0
    congestion_score = {"Low": 1.0, "Medium": 2.0, "High": 3.0, "Jam": 4.0}[sim_traffic]

    sim_row = pd.DataFrame(
        [
            {
                "Delivery_person_Age": float(sim_age),
                "Delivery_person_Ratings": float(sim_rating),
                "Weatherconditions": sim_weather,
                "Road_traffic_density": sim_traffic,
                "Vehicle_condition": 1.0,
                "Type_of_order": "Meal",
                "Type_of_vehicle": sim_vehicle,
                "multiple_deliveries": float(sim_multi),
                "Festival": sim_festival,
                "City": "Metropolitian",
                "route_distance_km": float(sim_distance),
                "adverse_weather_flag": adverse_flag,
                "traffic_congestion_score": congestion_score,
                "order_day": 15.0,
                "order_month": 3.0,
                "order_weekday": 2.0,
                "is_weekend": 0.0,
                "order_time_minutes": 1140.0,
                "order_hour": 19.0,
                "pickup_time_minutes": 1140.0 + float(sim_prep_wait),
                "pickup_hour": 19.0,
                "dispatch_pickup_wait_min": float(sim_prep_wait),
            }
        ]
    ).reindex(columns=artifacts["feature_columns"])

    pred_eta = float(np.clip(active_model.predict(sim_row)[0], 5.0, 120.0))
    risk_prob = float(np.clip((pred_eta - (late_sla_min - 10.0)) / 20.0, 0.0, 1.0))
    is_late = pred_eta >= late_sla_min

    res1, res2 = st.columns([1.05, 1.35])

    with res1:
        st.markdown('<div class="panel-card">', unsafe_allow_html=True)
        st.markdown("### Dispatch Forecast")
        st.metric(
            label="Estimated Transit Time (ETA)",
            value=f"{pred_eta:.1f} min",
            delta=f"{pred_eta - late_sla_min:+.1f} min vs {late_sla_min}m SLA",
            delta_color="inverse",
        )
        st.write("")
        if is_late:
            st.error(f"⚠️ **HIGH SLA RISK ({risk_prob:.0%}):** Predicted transit exceeds {late_sla_min}-minute SLA.")
        elif risk_prob >= 0.4:
            st.warning(f"🟡 **MODERATE SLA RISK ({risk_prob:.0%}):** Approaching {late_sla_min}-minute SLA limit.")
        else:
            st.success(f"✅ **ON-TIME DISPATCH ({risk_prob:.0%} risk):** Comfortable margin inside {late_sla_min}-minute SLA.")
        st.markdown("</div>", unsafe_allow_html=True)

    with res2:
        st.markdown('<div class="panel-card">', unsafe_allow_html=True)
        fig_gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=round(risk_prob * 100, 1),
                number={"suffix": "%", "font": {"size": 36}},
                title={"text": "Late-Delivery Risk Score", "font": {"size": 16}},
                gauge={
                    "axis": {"range": [0, 100], "tickwidth": 1},
                    "bar": {"color": "#DC2626" if is_late else "#0F766E"},
                    "bgcolor": "white",
                    "steps": [
                        {"range": [0, 40], "color": "#DCFCE7"},
                        {"range": [40, 70], "color": "#FEF9C3"},
                        {"range": [70, 100], "color": "#FEE2E2"},
                    ],
                    "threshold": {
                        "line": {"color": "#0F172A", "width": 3},
                        "thickness": 0.78,
                        "value": 50,
                    },
                },
            )
        )
        fig_gauge.update_layout(height=275, margin=dict(l=20, r=20, t=45, b=10), paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_gauge, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

# === TAB 2: MODEL BENCHMARKS & RESIDUAL AUDIT ===
with tab2:
    st.markdown('<div class="panel-card">', unsafe_allow_html=True)
    st.subheader("Linear Baselines vs. Regularized Polynomial Pipelines")
    st.dataframe(metrics_df, use_container_width=True, hide_index=True)
    st.markdown("</div>", unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown('<div class="panel-card">', unsafe_allow_html=True)
        fig_bar = px.bar(
            metrics_df,
            x="RMSE (min)",
            y="Model",
            orientation="h",
            color="RMSE (min)",
            color_continuous_scale="Tealgrn_r",
            title="Validation RMSE by Model (Lower is Better)",
        )
        fig_bar.update_layout(yaxis={"categoryorder": "total descending"}, height=370, paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_bar, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with c2:
        st.markdown('<div class="panel-card">', unsafe_allow_html=True)
        y_val = artifacts["y_val"]
        val_preds = artifacts["val_preds"]
        residuals = y_val - val_preds
        diag_df = pd.DataFrame({"Predicted ETA (min)": val_preds, "Residual (min)": residuals})

        fig_res = px.scatter(
            diag_df.sample(min(800, len(diag_df)), random_state=RANDOM_STATE),
            x="Predicted ETA (min)",
            y="Residual (min)",
            opacity=0.6,
            color_discrete_sequence=["#0F766E"],
            title=f"Residual Diagnostics ({best_name})",
        )
        fig_res.add_hline(y=0, line_dash="dash", line_color="#DC2626")
        fig_res.update_layout(height=370, paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_res, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

# === TAB 3: BATCH TEST SET SCORING ===
with tab3:
    st.markdown('<div class="panel-card">', unsafe_allow_html=True)
    st.subheader("Batch Inference on `test.csv`")
    st.caption("Upload a test CSV file to score all shipments with predicted ETA, SLA risk probability, and breach flags.")

    uploaded_test = st.file_uploader("Upload test.csv for batch predictions", type=["csv"], key="batch_test")
    if uploaded_test is not None:
        test_df = pd.read_csv(uploaded_test)
        X_test_feat = engineer_features(test_df).reindex(columns=artifacts["feature_columns"])
        batch_eta = np.clip(best_pipe.predict(X_test_feat), 5.0, 120.0)
        batch_risk = np.clip((batch_eta - (late_sla_min - 10.0)) / 20.0, 0.0, 1.0)

        id_series = test_df["ID"].astype(str).str.strip() if "ID" in test_df.columns else np.arange(len(test_df))
        out_df = pd.DataFrame(
            {
                "ID": id_series,
                "Time_taken(min)": np.round(batch_eta, 2),
                "late_delivery_risk_score": np.round(batch_risk, 3),
                "late_delivery_flag": (batch_eta >= late_sla_min).astype(int),
            }
        )

        b1, b2, b3 = st.columns(3)
        b1.metric("Total Shipments Scored", f"{len(out_df):,}")
        b2.metric("Average Predicted ETA", f"{out_df['Time_taken(min)'].mean():.1f} min")
        b3.metric("High SLA Risk Orders", f"{out_df['late_delivery_flag'].sum():,} ({out_df['late_delivery_flag'].mean():.1%})")

        st.dataframe(out_df.head(25), use_container_width=True, hide_index=True)
        csv_bytes = out_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="⬇️ Download submission.csv",
            data=csv_bytes,
            file_name="submission.csv",
            mime="text/csv",
        )
    else:
        st.info("Upload `test.csv` above to generate downloadable batch predictions.")
    st.markdown("</div>", unsafe_allow_html=True)

# === TAB 4: DATA & FEATURE EXPLORER ===
with tab4:
    explore_df = artifacts["X_clean"].copy()
    explore_df[TARGET_COL] = artifacts["y_clean"]

    e1, e2 = st.columns(2)
    with e1:
        st.markdown('<div class="panel-card">', unsafe_allow_html=True)
        if "Road_traffic_density" in explore_df.columns:
            fig_box = px.box(
                explore_df,
                x="Road_traffic_density",
                y=TARGET_COL,
                color="Road_traffic_density",
                color_discrete_sequence=["#0F766E", "#2563EB", "#D97706", "#DC2626"],
                title="Transit Time Distribution by Traffic Density",
            )
            fig_box.update_layout(paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig_box, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with e2:
        st.markdown('<div class="panel-card">', unsafe_allow_html=True)
        if "route_distance_km" in explore_df.columns:
            sample_exp = explore_df.dropna(subset=["route_distance_km"]).sample(
                min(800, len(explore_df.dropna(subset=["route_distance_km"]))), random_state=RANDOM_STATE
            )
            fig_sc = px.scatter(
                sample_exp,
                x="route_distance_km",
                y=TARGET_COL,
                color="Road_traffic_density" if "Road_traffic_density" in sample_exp.columns else None,
                opacity=0.65,
                title="Route Distance (km) vs. Delivery Transit Time",
            )
            fig_sc.update_layout(paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig_sc, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

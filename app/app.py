import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st


# --------------------------------------------------
# PROJECT PATHS AND MODEL IMPORT
# --------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from src.predict import predict_car_price

# --------------------------------------------------
# NAVIGATION CALLBACK
# --------------------------------------------------
def go_to_prediction():
    st.session_state["page_nav"] = "💰  Price Prediction"
# --------------------------------------------------
# PAGE CONFIG
# --------------------------------------------------
st.set_page_config(
    page_title="CarPrice AI | Smart Estimator",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --------------------------------------------------
# THEME
# --------------------------------------------------
if "dark_mode" not in st.session_state:
    st.session_state.dark_mode = False

dark = st.session_state.dark_mode

if dark:
    C = {
        "bg": "#0B1020",
        "surface": "#151D33",
        "surface2": "#1C2945",
        "text": "#F3F6FF",
        "muted": "#AAB6D3",
        "border": "#2B3858",
        "accent": "#8EA5FF",
        "accent2": "#B59BFF",
        "hero1": "#263B70",
        "hero2": "#493B78",
        "input": "#1C2945",
        "success": "#153D35",
    }
else:
    C = {
        "bg": "#F4F6FF",
        "surface": "#FFFFFF",
        "surface2": "#EEF1FF",
        "text": "#202B49",
        "muted": "#65708D",
        "border": "#E0E5F3",
        "accent": "#3457D5",
        "accent2": "#7655D8",
        "hero1": "#DCE7FF",
        "hero2": "#E5DCFF",
        "input": "#FFFFFF",
        "success": "#E4F8ED",
    }

st.markdown(
    f"""
    <style>
    :root {{
        color-scheme: {"dark" if dark else "light"};
    }}
    .stApp {{
        background: {C["bg"]};
        color: {C["text"]};
    }}
    [data-testid="stHeader"] {{
        background: transparent;
    }}
    [data-testid="stSidebar"] {{
        background: {C["surface"]};
        border-right: 1px solid {C["border"]};
    }}
    [data-testid="stSidebar"] * {{
        color: {C["text"]} !important;
        opacity: 1 !important;
    }}
    .block-container {{
        padding-top: 1.6rem;
        padding-bottom: 2.5rem;
        max-width: 1500px;
    }}
    h1, h2, h3, h4, p, label, li, .stMarkdown, [data-testid="stCaptionContainer"] {{
        color: {C["text"]} !important;
        opacity: 1 !important;
    }}
    .muted {{
        color: {C["muted"]} !important;
    }}
    .brand {{
        font-size: 1.65rem;
        font-weight: 850;
        letter-spacing: -0.6px;
        color: {C["text"]};
    }}
    .hero {{
        background: linear-gradient(115deg, {C["hero1"]}, {C["hero2"]});
        border: 1px solid {C["border"]};
        border-radius: 22px;
        padding: 28px 30px;
        margin: 8px 0 24px 0;
        box-shadow: 0 12px 32px rgba(30, 45, 90, 0.12);
    }}
    .hero h1, .hero h2, .hero p {{
        color: #FFFFFF !important;
    }}
    .hero p {{
        opacity: 0.9 !important;
        margin-bottom: 0;
    }}
    .eyebrow {{
        color: {C["accent"]} !important;
        font-size: 0.78rem;
        font-weight: 800;
        text-transform: uppercase;
        letter-spacing: 1.5px;
    }}
    .panel {{
        background: {C["surface"]};
        border: 1px solid {C["border"]};
        border-radius: 17px;
        padding: 18px 20px;
        margin-bottom: 14px;
    }}
    .metric-card {{
        background: {C["surface"]};
        border: 1px solid {C["border"]};
        border-radius: 16px;
        padding: 17px 18px;
        min-height: 112px;
        box-shadow: 0 5px 18px rgba(30, 45, 90, 0.05);
    }}
    .metric-label {{
        color: {C["muted"]} !important;
        font-size: 0.82rem;
        font-weight: 650;
    }}
    .metric-value {{
        color: {C["text"]} !important;
        font-size: 1.65rem;
        font-weight: 850;
        margin-top: 5px;
    }}
    .price-result {{
        background: {C["success"]};
        border: 1px solid {C["border"]};
        border-radius: 18px;
        padding: 24px;
        text-align: center;
    }}
    .price-result .amount {{
        font-size: clamp(2rem, 5vw, 3.2rem);
        font-weight: 900;
        color: {C["accent"]} !important;
        overflow-wrap: anywhere;
    }}
    div[data-testid="stForm"] {{
        background: {C["surface"]};
        border: 1px solid {C["border"]};
        border-radius: 17px;
        padding: 20px;
    }}
    /* Make every button and its nested text fully opaque and readable. */
    .stButton > button,
    div[data-testid="stFormSubmitButton"] > button,
    [data-testid="stDownloadButton"] > button {{
        background: linear-gradient(100deg, #3457D5, #7655D8) !important;
        color: #FFFFFF !important;
        border: 1px solid #3457D5 !important;
        border-radius: 11px !important;
        font-weight: 750 !important;
        opacity: 1 !important;
        min-height: 2.8rem;
    }}
    .stButton > button *,
    div[data-testid="stFormSubmitButton"] > button *,
    [data-testid="stDownloadButton"] > button * {{
        color: #FFFFFF !important;
        fill: #FFFFFF !important;
        opacity: 1 !important;
    }}
    .stButton > button:hover,
    div[data-testid="stFormSubmitButton"] > button:hover {{
        background: #263FAD !important;
        border-color: #263FAD !important;
    }}
    input, textarea, [data-baseweb="select"] > div {{
        background-color: {C["input"]} !important;
    }}
    [data-testid="stMetric"] {{
        background: {C["surface"]};
        border: 1px solid {C["border"]};
        border-radius: 14px;
        padding: 12px 15px;
    }}
    [data-testid="stMetricLabel"], [data-testid="stMetricValue"],
    [data-testid="stMetricDelta"] {{
        color: {C["text"]} !important;
        opacity: 1 !important;
    }}
    hr {{
        border-color: {C["border"]};
    }}

/* ===== GLOBAL TEXT VISIBILITY ===== */

/* Main dashboard headings */
.stMain h1,
.stMain h2,
.stMain h3,
.stMain h4,
.stMain h5 {
    color: #172554 !important;
    font-weight: 700 !important;
}

/* Main dashboard paragraphs and labels */
.stMain p,
.stMain label,
.stMain .stMarkdown,
.stMain [data-testid="stMetricLabel"],
.stMain [data-testid="stMetricValue"] {
    color: #334155 !important;
}

/* Hero banner text */
.stMain .hero h1,
.stMain .hero h2,
.stMain .hero p {
    color: #172554 !important;
}

/* Buttons */
.stButton > button {
    background-color: #263B80 !important;
    color: #FFFFFF !important;
    border: 1px solid #263B80 !important;
    font-weight: 700 !important;
    border-radius: 10px !important;
}

.stButton > button p {
    color: #FFFFFF !important;
}

.stButton > button:hover {
    background-color: #4059B5 !important;
    color: #FFFFFF !important;
}

/* Input labels */
.stTextInput label,
.stNumberInput label,
.stSelectbox label,
.stSlider label {
    color: #172554 !important;
    font-weight: 600 !important;
}

    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------
# DATASET LOADER FOR INSIGHTS
# --------------------------------------------------
@st.cache_data
def load_car_data():
    data_dir = BASE_DIR / "data"
    candidates = [
        data_dir / "car_MSRP.csv",
        data_dir / "car_msrp.csv",
        data_dir / "cars.csv",
        BASE_DIR / "car_MSRP.csv",
    ]
    csv_path = next((p for p in candidates if p.exists()), None)
    if csv_path is None and data_dir.exists():
        matches = list(data_dir.glob("*.csv"))
        if matches:
            csv_path = matches[0]
    if csv_path is None:
        return None

    data = pd.read_csv(csv_path)
    data.columns = (
        data.columns.str.strip()
        .str.lower()
        .str.replace(r"[^a-z0-9]+", "_", regex=True)
        .str.strip("_")
    )
    rename = {
        "msrp": "msrp",
        "make": "make",
        "model": "model",
        "year": "year",
        "engine_hp": "engine_hp",
        "engine_h_p": "engine_hp",
        "highway_mpg": "highway_mpg",
        "city_mpg": "city_mpg",
    }
    data = data.rename(columns=rename)
    if "msrp" not in data.columns:
        return None
    data["msrp"] = pd.to_numeric(data["msrp"], errors="coerce")
    for col in ["year", "engine_hp", "highway_mpg", "city_mpg"]:
        if col in data.columns:
            data[col] = pd.to_numeric(data[col], errors="coerce")
    data = data.dropna(subset=["msrp"])
    return data


car_data = load_car_data()


# --------------------------------------------------
# REUSABLE DISPLAY HELPERS
# --------------------------------------------------
def metric_card(label, value, note=""):
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="muted" style="font-size:0.75rem; margin-top:4px;">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def section_heading(title, subtitle=None):
    st.markdown(f"## {title}")
    if subtitle:
        st.markdown(f'<p class="muted">{subtitle}</p>', unsafe_allow_html=True)


# --------------------------------------------------
# SIDEBAR NAVIGATION
# --------------------------------------------------
with st.sidebar:
    st.markdown(
        """
        <div style="padding:10px 4px 18px 4px;">
            <div style="font-size:2.5rem;">🚘</div>
            <div class="brand">CarPrice AI</div>
            <div class="muted" style="font-size:0.78rem;">SMART VEHICLE VALUATION</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.toggle("🌙 Dark mode", key="dark_mode")
    st.markdown("---")
    nav_options = [
        "🏠  Dashboard",
        "💰  Price Prediction",
        "📊  Data Insights",
        "🧠  Model Performance",
        "ℹ️  About Project",
    ]
    if "page_nav" not in st.session_state:
        st.session_state["page_nav"] = nav_options[0]
    page = st.radio(
        "NAVIGATION",
        nav_options,
        key="page_nav",
        label_visibility="visible",
    )
    st.markdown("---")
    st.markdown("**MODEL STATUS**")
    st.success("Decision Tree model loaded")
    st.caption("Prediction currency: USD")
    st.caption("Built with Python · Streamlit · Scikit-learn")


# --------------------------------------------------
# COMMON HEADER
# --------------------------------------------------
st.markdown(
    """
    <div class="hero">
        <div class="eyebrow" style="color:#FFFFFF !important;">MACHINE LEARNING · AUTOMOTIVE ANALYTICS</div>
        <h1 style="margin:8px 0;">Car Price Prediction Studio</h1>
        <p>Explore vehicle trends, understand model performance, and estimate a car's value in seconds.</p>
    </div>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------
# DASHBOARD HOME
# --------------------------------------------------
if page == "🏠  Dashboard":
    section_heading("Your overview", "A quick look at the prediction engine and the dataset.")

    d1, d2, d3, d4 = st.columns(4)
    with d1:
        metric_card("SELECTED MODEL", "Decision Tree", "Tuned regression model")
    with d2:
        metric_card("TEST R² SCORE", "97.34%", "Explains test-set variation")
    with d3:
        metric_card("TEST MAE", "$3,458", "Mean absolute error")
    with d4:
        metric_card("TEST RMSE", "$11,353.67", "Root mean squared error")

    st.write("")
    left, right = st.columns([1.35, 1])
    with left:
        st.markdown("### 🚀 Start here")
        st.markdown(
            """
            <div class="panel">
                <h3>Estimate a vehicle's value</h3>
                <p class="muted">Enter the car's manufacturer, model, year, engine and other specifications.
                The trained model will return an estimated MSRP in US dollars.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.button(
    "Open Price Prediction →",
    use_container_width=True,
    on_click=go_to_prediction
)
    with right:
        st.markdown("### ✨ What you can explore")
        st.markdown(
            """
            - **Data Insights:** price distribution and vehicle trends.
            - **Model Performance:** evaluation metrics and model selection.
            - **About Project:** workflow, features and limitations.
            """
        )

    if car_data is not None:
        st.markdown("### 📈 Dataset snapshot")
        a, b, c = st.columns(3)
        with a:
            metric_card("AVAILABLE RECORDS", f"{len(car_data):,}", "Rows loaded from your local CSV")
        with b:
            metric_card("AVERAGE MSRP", f"${car_data['msrp'].mean():,.0f}", "Across available records")
        with c:
            metric_card("MEDIAN MSRP", f"${car_data['msrp'].median():,.0f}", "Across available records")
        st.markdown("### Car price distribution")
        chart_data = car_data[["msrp"]].dropna()
        st.bar_chart(
            chart_data.assign(price_band=pd.cut(chart_data["msrp"], bins=20, duplicates="drop"))
            .groupby("price_band", observed=False)
            .size()
            .rename("Number of cars")
        )
    else:
        st.info("Add your original car_MSRP.csv file to the project's data folder to activate dataset graphs.")


# --------------------------------------------------
# PRICE PREDICTION
# --------------------------------------------------
elif page == "💰  Price Prediction":
    section_heading("Predict a car's price", "Fill in the vehicle specifications and get an instant estimate.")

    form_col, result_col = st.columns([1.35, 0.85], gap="large")

    with form_col:
        with st.form("car_prediction_form", clear_on_submit=False):
            st.markdown("### 🚘 Vehicle information")
            c1, c2 = st.columns(2)
            with c1:
                make = st.selectbox(
                    "Car Manufacturer",
                    ["Audi", "BMW", "Ford", "Honda", "Hyundai", "Mercedes-Benz",
                     "Nissan", "Toyota", "Volkswagen", "Other"],
                )
                car_model = st.text_input("Car Model", value="A6")
                year = st.number_input("Manufacturing Year", 1990, 2026, 2020)
                engine_hp = st.number_input("Engine Horsepower (HP)", 1, 1500, 248)
                engine_cylinders = st.selectbox("Engine Cylinders", [3, 4, 5, 6, 8, 10, 12, 16])
                engine_fuel_type = st.selectbox(
                    "Fuel Type",
                    ["regular unleaded", "premium unleaded (required)",
                     "premium unleaded (recommended)", "diesel", "electric",
                     "flex-fuel (unleaded/E85)"],
                )
                transmission_type = st.selectbox(
                    "Transmission", ["AUTOMATIC", "MANUAL", "AUTOMATED_MANUAL", "DIRECT_DRIVE"]
                )
            with c2:
                driven_wheels = st.selectbox(
                    "Drive Type",
                    ["front wheel drive", "rear wheel drive", "all wheel drive", "four wheel drive"],
                )
                number_of_doors = st.selectbox("Number of Doors", [2, 3, 4])
                market_category = st.text_input("Market Category", value="Luxury,Performance")
                vehicle_size = st.selectbox("Vehicle Size", ["Compact", "Midsize", "Large"])
                vehicle_style = st.selectbox(
                    "Vehicle Style",
                    ["Sedan", "Coupe", "SUV", "Hatchback", "Convertible", "Wagon", "Pickup", "Van"],
                )
                highway_mpg = st.number_input("Highway MPG", 1, 150, 29)
                city_mpg = st.number_input("City MPG", 1, 150, 22)
                popularity = st.number_input("Popularity", 0, 6000, 2000)

            submitted = st.form_submit_button("🚀  Predict Car Price", use_container_width=True)

    with result_col:
        st.markdown("### 🏆 Prediction result")
        if "predicted_price" in st.session_state:
            price = st.session_state["predicted_price"]
            car_name = st.session_state.get("predicted_car", "Your vehicle")
            st.markdown(
                f"""
                <div class="price-result">
                    <div style="font-size:2rem;">✨</div>
                    <div style="font-weight:750;">Estimated value for {car_name}</div>
                    <div class="amount">${price:,.2f}</div>
                    <div class="muted">Estimated MSRP · USD</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.write("")
            st.caption("This is a model estimate, not a guaranteed market selling price.")
        else:
            st.markdown(
                """
                <div class="panel" style="text-align:center; padding:35px 18px;">
                    <div style="font-size:4rem;">🚗</div>
                    <h3>Ready when you are</h3>
                    <p class="muted">Your estimated price will appear here after you submit the form.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("### Model quality")
        st.metric("Test R² Score", "97.34%")
        st.metric("Mean Absolute Error", "$3,458.03")
        st.metric("Root Mean Squared Error", "$11,353.67")

    if submitted:
        if not car_model.strip():
            st.error("Please enter the car model.")
        else:
            car_details = {
                "make": make,
                "model": car_model.strip(),
                "year": year,
                "engine_fuel_type": engine_fuel_type,
                "engine_hp": engine_hp,
                "engine_cylinders": engine_cylinders,
                "transmission_type": transmission_type,
                "driven_wheels": driven_wheels,
                "number_of_doors": number_of_doors,
                "market_category": market_category,
                "vehicle_size": vehicle_size,
                "vehicle_style": vehicle_style,
                "highway_mpg": highway_mpg,
                "city_mpg": city_mpg,
                "popularity": popularity,
            }
            try:
                with st.spinner("Analysing vehicle specifications..."):
                    predicted_price = predict_car_price(car_details)
                st.session_state["predicted_price"] = predicted_price
                st.session_state["predicted_car"] = f"{make} {car_model.strip()}"
                st.rerun()
            except Exception as exc:
                st.error(f"Prediction failed: {exc}")


# --------------------------------------------------
# DATA INSIGHTS
# --------------------------------------------------
elif page == "📊  Data Insights":
    section_heading("Explore the car dataset", "Interactive visual summaries based on the CSV in your data folder.")

    if car_data is None:
        st.warning(
            "I couldn't find a readable car dataset. Place the original `car_MSRP.csv` "
            "inside the project's `data` folder, then restart the app to enable these charts."
        )
    else:
        k1, k2, k3, k4 = st.columns(4)
        with k1:
            metric_card("CAR RECORDS", f"{len(car_data):,}", "Rows in loaded dataset")
        with k2:
            metric_card("AVERAGE PRICE", f"${car_data['msrp'].mean():,.0f}", "USD")
        with k3:
            metric_card("MEDIAN PRICE", f"${car_data['msrp'].median():,.0f}", "USD")
        with k4:
            if "make" in car_data.columns:
                metric_card("MANUFACTURERS", f"{car_data['make'].nunique():,}", "Unique makes")
            else:
                metric_card("MANUFACTURERS", "N/A", "Make column not found")

        left, right = st.columns(2)
        with left:
            st.markdown("### 💵 MSRP distribution")
            price_data = car_data["msrp"].dropna().clip(upper=car_data["msrp"].quantile(0.99))
            hist = pd.cut(price_data, bins=18).value_counts().sort_index()
            hist.index = hist.index.astype(str)
            st.bar_chart(hist.rename("Cars"))
            st.caption("The top 1% price values are clipped only for chart readability.")
        with right:
            st.markdown("### 🏭 Top manufacturers")
            if "make" in car_data.columns:
                makes = car_data["make"].fillna("Unknown").value_counts().head(12)
                st.bar_chart(makes.rename("Number of cars"))
            else:
                st.info("The dataset does not contain a make column.")

        left, right = st.columns(2)
        with left:
            st.markdown("### 📅 Average MSRP by year")
            if {"year", "msrp"}.issubset(car_data.columns):
                by_year = car_data.dropna(subset=["year", "msrp"]).groupby("year")["msrp"].mean()
                st.line_chart(by_year.rename("Average MSRP"))
            else:
                st.info("Year column not available.")
        with right:
            st.markdown("### ⚙️ Horsepower vs. MSRP")
            if {"engine_hp", "msrp"}.issubset(car_data.columns):
                scatter = car_data[["engine_hp", "msrp"]].dropna()
                scatter = scatter[scatter["msrp"] <= scatter["msrp"].quantile(0.98)]
                st.scatter_chart(scatter, x="engine_hp", y="msrp")
            else:
                st.info("Engine horsepower column not available.")

        if {"vehicle_style", "msrp"}.issubset(car_data.columns):
            st.markdown("### 🚙 Average price by vehicle style")
            style_prices = (
                car_data.dropna(subset=["vehicle_style", "msrp"])
                .groupby("vehicle_style")["msrp"]
                .mean()
                .sort_values(ascending=False)
                .head(12)
            )
            st.bar_chart(style_prices.rename("Average MSRP"))


# --------------------------------------------------
# MODEL PERFORMANCE
# --------------------------------------------------
elif page == "🧠  Model Performance":
    section_heading("Model performance", "Evaluation results from the held-out test set in Sprint 3.")

    p1, p2, p3 = st.columns(3)
    with p1:
        metric_card("TEST R²", "0.9734", "Higher is better")
    with p2:
        metric_card("TEST MAE", "$3,458.03", "Lower is better")
    with p3:
        metric_card("TEST RMSE", "$11,353.67", "Lower is better")

    st.markdown("### 📊 Tuned model comparison")
    comparison = pd.DataFrame(
        {
            "Model": ["Decision Tree", "Random Forest", "Gradient Boosting"],
            "MAE (USD)": [3458.03, 3733.46, 6263.83],
            "RMSE (USD)": [11353.67, 23798.95, 14122.25],
            "R² Score": [0.9734, 0.8831, 0.9588],
        }
    ).set_index("Model")
    st.dataframe(comparison.style.format({
        "MAE (USD)": "${:,.2f}",
        "RMSE (USD)": "${:,.2f}",
        "R² Score": "{:.4f}",
    }), use_container_width=True)

    st.markdown("### R² score comparison")
    st.bar_chart(comparison[["R² Score"]])
    st.markdown("### Error comparison")
    st.bar_chart(comparison[["MAE (USD)", "RMSE (USD)"]])

    st.markdown(
        """
        <div class="panel">
            <h3>🏅 Selected model: Tuned Decision Tree Regressor</h3>
            <p class="muted">It achieved the strongest test-set results among the tuned candidates,
            with an R² score of 0.9734 and a mean absolute error of approximately $3,458.</p>
            <p class="muted"><b>Interpretation:</b> R² describes the proportion of test-set price
            variation explained by the model. MAE is the average absolute prediction error.
            RMSE penalizes larger errors more strongly.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption("These are the recorded Sprint 3 evaluation results; they are not recalculated by the dashboard.")


# --------------------------------------------------
# ABOUT PROJECT
# --------------------------------------------------
elif page == "ℹ️  About Project":
    section_heading("About this project", "An end-to-end machine learning application for estimating vehicle MSRP.")

    st.markdown(
        """
        <div class="panel">
            <h3>🎯 Problem statement</h3>
            <p class="muted">Estimate a vehicle's Manufacturer's Suggested Retail Price (MSRP)
            from its specifications using a supervised machine learning regression model.</p>
        </div>
        <div class="panel">
            <h3>🧰 Technology stack</h3>
            <p class="muted">Python · Pandas · NumPy · Scikit-learn · Joblib · Streamlit</p>
        </div>
        <div class="panel">
            <h3>🔬 Project workflow</h3>
            <p class="muted">Data understanding → Cleaning → Exploratory data analysis →
            Feature engineering → Model building → Evaluation → Hyperparameter tuning →
            Pipeline serialization → Streamlit deployment.</p>
        </div>
        <div class="panel">
            <h3>⚠️ Important limitation</h3>
            <p class="muted">The estimate is based on patterns learned from the training dataset.
            It is not a live market quotation and may be less reliable for rare, newly released,
            or ultra-luxury vehicles.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------
st.markdown("---")
st.markdown(
    f'<p style="text-align:center;color:{C["muted"]};font-size:0.8rem;">'
    "CarPrice AI · Machine Learning Car Valuation · Built with Streamlit</p>",
    unsafe_allow_html=True,
)

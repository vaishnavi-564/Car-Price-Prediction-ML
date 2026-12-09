
import sys
from pathlib import Path

import streamlit as st

# Make the main project folder accessible
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from src.predict import predict_car_price


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Car Price Prediction",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded"
)


# --------------------------------------------------
# CUSTOM CSS – COLORS AND DESIGN
# --------------------------------------------------

st.markdown("""
<style>

.stApp {
    background-color: #F4F5FF;
}

[data-testid="stSidebar"] {
    background-color: #17213D;
}

[data-testid="stSidebar"] * {
    color: white;
}

.main-title {
    font-size: 30px;
    font-weight: 800;
    color: #202B59;
}

.subtitle {
    color: #737B99;
    font-size: 14px;
}

.hero {
    background: linear-gradient(110deg, #DCE5FF, #C9C8FF);
    padding: 25px;
    border-radius: 15px;
    margin: 18px 0;
    color: #202B59;
}

.hero h2 {
    margin: 0;
    font-size: 23px;
}

.hero p {
    margin-bottom: 0;
    color: #46527C;
}

.section-title {
    color: #25315D;
    font-size: 19px;
    font-weight: 750;
    margin-bottom: 10px;
}

.info-card {
    background: white;
    padding: 18px;
    border-radius: 13px;
    border: 1px solid #E5E8F5;
    margin-bottom: 12px;
}

.success-card {
    background: #E2F8EA;
    border: 1px solid #B9EBCB;
    padding: 20px;
    border-radius: 13px;
    color: #176B3A;
}

.price {
    font-size: 34px;
    font-weight: 800;
    color: #2855D9;
}

.stButton > button {
    background: linear-gradient(90deg, #4263EB, #7856E8);
    color: white;
    border: none;
    border-radius: 9px;
    padding: 10px 20px;
    font-weight: 700;
}

.stButton > button:hover {
    background: #304CC5;
    color: white;
}

div[data-testid="stForm"] {
    background: white;
    padding: 20px;
    border-radius: 14px;
    border: 1px solid #E5E8F5;
}

/* Fix button visibility */
.stButton > button {
    background-color: #263B80 !important;
    color: #FFFFFF !important;
    border: 1px solid #263B80 !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
}

.stButton > button:hover {
    background-color: #4059B5 !important;
    color: #FFFFFF !important;
    border: 1px solid #4059B5 !important;
}

/* Fix button text inside nested elements */
.stButton > button p {
    color: #FFFFFF !important;
}

/* FIX: Make dashboard text clearly visible */

/* General text */
.stApp p,
.stApp li,
.stApp label,
.stApp .stMarkdown,
.stApp [data-testid="stWidgetLabel"] {
    color: #26334D !important;
    opacity: 1 !important;
}

/* Input field labels */
.stApp .stSelectbox label,
.stApp .stTextInput label,
.stApp .stNumberInput label,
.stApp .stMultiSelect label {
    color: #26334D !important;
    font-weight: 600 !important;
}

/* Metric labels and values */
.stApp [data-testid="stMetricLabel"],
.stApp [data-testid="stMetricValue"],
.stApp [data-testid="stMetricDelta"] {
    color: #26334D !important;
    opacity: 1 !important;
}

/* Headings */
.stApp h1,
.stApp h2,
.stApp h3,
.stApp h4 {
    color: #172554 !important;
    opacity: 1 !important;
}

/* Prediction result text */
.stApp [data-testid="stMarkdownContainer"] p {
    color: #26334D !important;
    opacity: 1 !important;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.markdown("""
    <div style="text-align:center; padding:15px 0;">
        <div style="font-size:48px;">🚘</div>
        <h2 style="margin:0;">CarPrice AI</h2>
        <small>Automate • Analyze • Predict</small>
    </div>
    <hr>
    """, unsafe_allow_html=True)

    st.markdown("### Project Workflow")

    steps = [
        "Data Understanding",
        "Data Cleaning",
        "Exploratory Analysis",
        "Feature Engineering",
        "Model Training",
        "Model Optimization",
        "Price Prediction"
    ]

    for i, step in enumerate(steps):
        if i < 6:
            symbol = "✅"
        else:
            symbol = "🔵"

        st.markdown(
            f"<p style='font-size:14px;'>{symbol} &nbsp; {i+1}. {step}</p>",
            unsafe_allow_html=True
        )

    st.markdown("---")

    st.markdown("""
    <div style="
        background:#303C70;
        padding:15px;
        border-radius:12px;">
        <h4>💡 Smart Tip</h4>
        <p style="font-size:13px;">
        Enter accurate engine and vehicle details
        for a more meaningful price estimate.
        </p>
    </div>
    """, unsafe_allow_html=True)


# --------------------------------------------------
# HEADER
# --------------------------------------------------

header_col1, header_col2 = st.columns([5, 1])

with header_col1:
    st.markdown(
        '<div class="main-title">🚗 Car Price Prediction System</div>',
        unsafe_allow_html=True
    )
    st.markdown(
        '<div class="subtitle">Estimate your car value using Machine Learning</div>',
        unsafe_allow_html=True
    )

with header_col2:
    st.markdown("### ☀️ Light Mode")


# --------------------------------------------------
# HERO BANNER
# --------------------------------------------------

st.markdown("""
<div class="hero">
    <h2>✨ From Car Details to Price Prediction!</h2>
    <p>
    Enter your vehicle specifications and let our trained
    Machine Learning model estimate its price.
    </p>
</div>
""", unsafe_allow_html=True)


# --------------------------------------------------
# MODEL SUMMARY CARDS
# --------------------------------------------------

st.markdown('<div class="section-title">📊 Model Overview</div>',
            unsafe_allow_html=True)

m1, m2, m3 = st.columns(3)

with m1:
    st.metric("Selected Model", "Decision Tree")

with m2:
    st.metric("Test R² Score", "97.34%")

with m3:
    st.metric("Test MAE", "$3,458")


st.markdown("---")


# --------------------------------------------------
# CAR DETAILS FORM
# --------------------------------------------------

left_col, right_col = st.columns([1.45, 1])

with left_col:

    st.markdown(
        '<div class="section-title">🚘 Enter Your Car Details</div>',
        unsafe_allow_html=True
    )

    with st.form("car_prediction_form"):

        col1, col2 = st.columns(2)

        with col1:
            make = st.selectbox(
                "Car Manufacturer",
                ["Audi", "BMW", "Ford", "Honda", "Hyundai",
                 "Mercedes-Benz", "Nissan", "Toyota", "Volkswagen",
                 "Other"]
            )

            car_model = st.text_input(
                "Car Model",
                value="A6"
            )

            year = st.number_input(
                "Manufacturing Year",
                min_value=1990,
                max_value=2026,
                value=2020
            )

            engine_hp = st.number_input(
                "Engine Horsepower (HP)",
                min_value=1,
                max_value=1500,
                value=248
            )

            engine_cylinders = st.selectbox(
                "Engine Cylinders",
                [3, 4, 5, 6, 8, 10, 12, 16]
            )

            engine_fuel_type = st.selectbox(
                "Fuel Type",
                [
                    "regular unleaded",
                    "premium unleaded (required)",
                    "premium unleaded (recommended)",
                    "diesel",
                    "electric",
                    "flex-fuel (unleaded/E85)"
                ]
            )

            transmission_type = st.selectbox(
                "Transmission",
                [
                    "AUTOMATIC",
                    "MANUAL",
                    "AUTOMATED_MANUAL",
                    "DIRECT_DRIVE"
                ]
            )

        with col2:

            driven_wheels = st.selectbox(
                "Drive Type",
                [
                    "front wheel drive",
                    "rear wheel drive",
                    "all wheel drive",
                    "four wheel drive"
                ]
            )

            number_of_doors = st.selectbox(
                "Number of Doors",
                [2, 3, 4]
            )

            market_category = st.text_input(
                "Market Category",
                value="Luxury,Performance"
            )

            vehicle_size = st.selectbox(
                "Vehicle Size",
                ["Compact", "Midsize", "Large"]
            )

            vehicle_style = st.selectbox(
                "Vehicle Style",
                [
                    "Sedan",
                    "Coupe",
                    "SUV",
                    "Hatchback",
                    "Convertible",
                    "Wagon",
                    "Pickup",
                    "Van"
                ]
            )

            highway_mpg = st.number_input(
                "Highway MPG",
                min_value=1,
                max_value=150,
                value=29
            )

            city_mpg = st.number_input(
                "City MPG",
                min_value=1,
                max_value=150,
                value=22
            )

            popularity = st.number_input(
                "Popularity",
                min_value=0,
                max_value=6000,
                value=2000
            )

        submitted = st.form_submit_button(
            "🚀 Predict Car Price",
            use_container_width=True
        )


    # --------------------------------------------------
    # PREDICTION
    # --------------------------------------------------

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
                "popularity": popularity
            }

            try:
                with st.spinner("Analyzing vehicle details..."):

                    predicted_price = predict_car_price(car_details)

                    st.session_state["predicted_price"] = predicted_price
                    st.session_state["predicted_car"] = (
                        f"{make} {car_model.strip()}"
                    )

            except Exception as e:
                st.error(f"Prediction failed: {e}")


# --------------------------------------------------
# RESULTS PANEL
# --------------------------------------------------

with right_col:

    st.markdown(
        '<div class="section-title">🏆 Prediction Results</div>',
        unsafe_allow_html=True
    )

    if "predicted_price" in st.session_state:

        price = st.session_state["predicted_price"]
        car_name = st.session_state["predicted_car"]

        st.markdown(f"""
        <div class="success-card">
            <h3>✅ Prediction Completed!</h3>
            <p>Estimated value for {car_name}</p>
            <div class="price">${price:,.2f}</div>
            <p>Estimated Price in USD</p>
        </div>
        """, unsafe_allow_html=True)

        st.write("")

        st.markdown(
    '<h3 style="color: black;">📌 Price Summary</h3>',
    unsafe_allow_html=True
)

        st.metric(
            "Predicted Car Price",
            f"${price:,.2f}"
        )

        st.caption(
            "This is a machine learning estimate, not a guaranteed "
            "market selling price."
        )

    else:

        st.markdown("""
        <div class="info-card">
            <h3>🔍 Waiting for Prediction</h3>
            <p>
            Your estimated car price will appear here
            after you submit the vehicle details.
            </p>
            <div style="font-size:65px; text-align:center;">
                🚘
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("")

    st.markdown(
    '<h3 style="color: black;">🧠 Model Performance</h3>',
    unsafe_allow_html=True
)

    st.metric("Mean Absolute Error", "$3,458.03")
    st.metric("Root Mean Squared Error", "$11,353.67")
    st.metric("R² Score", "97.34%")


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.markdown("---")

st.markdown(
    "<center style='color:#7B8199;'>"
    "Car Price Prediction System | Built with Python, "
    "Scikit-learn and Streamlit"
    "</center>",
    unsafe_allow_html=True
)

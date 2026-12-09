

import sys
from pathlib import Path

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib

# --------------------------------------------------
# PATHS AND CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODEL_PATH = BASE_DIR / "models" / "model.pkl"

sys.path.insert(0, str(BASE_DIR))

from src.predict import predict_car_price

st.set_page_config(
    page_title="Car Price Prediction Studio",
    page_icon="🚗",
    layout="wide"
)

# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

@st.cache_data
def load_car_data():
    path = DATA_DIR / "car_MSRP.csv"

    df = pd.read_csv(path)

    df.columns = (
        df.columns.str.strip()
        .str.lower()
        .str.replace(" ", "_", regex=False)
    )

    df = df.rename(columns={
        "msrp_(manufacturer's_suggested_retail_price)": "msrp"
    })

    return df.drop_duplicates().reset_index(drop=True)


@st.cache_data
def load_prediction_results():
    path = DATA_DIR / "prediction_results.csv"
    return pd.read_csv(path)


@st.cache_data
def load_model_comparison():
    path = DATA_DIR / "model_comparison.csv"
    return pd.read_csv(path)


@st.cache_resource
def load_saved_model():
    return joblib.load(MODEL_PATH)


# --------------------------------------------------
# THEME SWITCH
# --------------------------------------------------

if "dark_mode" not in st.session_state:
    st.session_state.dark_mode = False

with st.sidebar:
    st.markdown("## 🚗 Car Studio")
    st.caption("Machine Learning Dashboard")

    st.session_state.dark_mode = st.toggle(
        "🌙 Dark Mode",
        value=st.session_state.dark_mode
    )

if st.session_state.dark_mode:

    BG = "#171329"
    SIDEBAR = "#211B3A"
    CARD = "#292244"
    TEXT = "#F5F1FF"
    MUTED = "#C4BBDD"
    PRIMARY = "#B69CFF"
    BORDER = "#493D68"

else:

    BG = "#F3EFFB"
    SIDEBAR = "#E9E1F7"
    CARD = "#FFFFFF"
    TEXT = "#30234B"
    MUTED = "#756889"
    PRIMARY = "#7952B3"
    BORDER = "#E4D9F2"


# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown(f"""
<style>

.stApp {{
    background-color: {BG};
    color: {TEXT};
}}

[data-testid="stSidebar"] {{
    background-color: {SIDEBAR};
}}

.stApp h1,
.stApp h2,
.stApp h3,
.stApp h4 {{
    color: {TEXT};
    font-weight: 700;
}}

.stApp p,
.stApp label,
.stApp span {{
    color: {TEXT};
}}

[data-testid="stMetric"] {{
    background-color: {CARD};
    border: 1px solid {BORDER};
    padding: 18px;
    border-radius: 15px;
}}

[data-testid="stMetricValue"] {{
    color: {PRIMARY};
    font-weight: 700;
}}

[data-testid="stMetricLabel"] {{
    color: {MUTED};
}}

.stButton > button,
.stFormSubmitButton > button {{
    background-color: {PRIMARY};
    color: white;
    border: none;
    border-radius: 10px;
    font-weight: 700;
    padding: 10px 18px;
}}

.stButton > button:hover,
.stFormSubmitButton > button:hover {{
    background-color: #60408F;
    color: white;
}}

.stTextInput input,
.stNumberInput input,
.stSelectbox div[data-baseweb="select"] {{
    border-radius: 8px;
}}

.hero {{
    background: linear-gradient(120deg, #8060B8, #B69CDB);
    padding: 35px;
    border-radius: 20px;
    margin-bottom: 25px;
}}

.hero h1 {{
    color: white !important;
    font-size: 36px;
}}

.hero p {{
    color: #FFFFFF !important;
    font-size: 16px;
}}

.info-card {{
    background-color: {CARD};
    border: 1px solid {BORDER};
    padding: 20px;
    border-radius: 15px;
    margin-bottom: 15px;
}}

div[data-testid="stPlotlyChart"] {{
    background-color: {CARD};
    border-radius: 12px;
    padding: 8px;
}}

hr {{
    border-color: {BORDER};
}}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# SIDEBAR NAVIGATION
# --------------------------------------------------

with st.sidebar:

    st.markdown("---")

    page = st.radio(
        "NAVIGATION",
        [
            "🏠 Home",
            "💰 Price Prediction",
            "📊 Data Insights",
            "🧠 Model Performance"
        ],
        label_visibility="visible"
    )

    st.markdown("---")
    st.caption("Car Price Prediction System")
    st.caption("Built with Python & Machine Learning")


# --------------------------------------------------
# COMMON PAGE HEADER
# --------------------------------------------------

st.markdown("""
<div class="hero">
    <h1>Car Price Prediction Studio 🚗</h1>
    <p>Explore vehicle insights, predict prices and evaluate machine learning models.</p>
</div>
""", unsafe_allow_html=True)


# --------------------------------------------------
# HOME PAGE
# --------------------------------------------------

if page == "🏠 Home":

    st.subheader("Welcome to your ML Dashboard")

    st.write(
        "An end-to-end machine learning application that estimates "
        "car prices using vehicle specifications."
    )

    try:
        df = load_car_data()

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Total Cars", f"{len(df):,}")
        col2.metric("Car Features", "15")
        col3.metric("Average MSRP", f"${df['msrp'].mean():,.0f}")
        col4.metric("Median MSRP", f"${df['msrp'].median():,.0f}")

    except Exception as e:
        st.warning(f"Could not load dataset: {e}")

    st.markdown("### Project Overview")

    c1, c2 = st.columns(2)

    with c1:
        st.markdown("""
        <div class="info-card">
            <h3>📊 Data Insights</h3>
            Explore car prices, brands, vehicle styles,
            horsepower and other dataset patterns.
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown("""
        <div class="info-card">
            <h3>💰 Price Prediction</h3>
            Enter vehicle specifications and estimate
            its manufacturer suggested retail price.
        </div>
        """, unsafe_allow_html=True)

    c3, c4 = st.columns(2)

    with c3:
        st.markdown("""
        <div class="info-card">
            <h3>🧠 Model Evaluation</h3>
            Compare regression algorithms using MAE,
            RMSE and R-squared.
        </div>
        """, unsafe_allow_html=True)

    with c4:
        st.markdown("""
        <div class="info-card">
            <h3>⚙️ ML Pipeline</h3>
            Preprocessing, feature engineering,
            model training and prediction.
        </div>
        """, unsafe_allow_html=True)

    st.markdown("### Selected Model")

    st.success(
        "Decision Tree Regressor — selected after model "
        "optimization and evaluation."
    )

    st.info("Use the navigation menu on the left to explore the dashboard.")


# --------------------------------------------------
# PRICE PREDICTION PAGE
# --------------------------------------------------

elif page == "💰 Price Prediction":

    st.subheader("Estimate Your Car Price")

    st.write("Enter the car specifications below.")

    with st.form("car_prediction_form"):

        col1, col2 = st.columns(2)

        with col1:

            make = st.text_input("Car Make", value="Audi")
            model = st.text_input("Car Model", value="A6")

            year = st.number_input(
                "Manufacturing Year",
                min_value=1990,
                max_value=2026,
                value=2020
            )

            engine_hp = st.number_input(
                "Engine Horsepower",
                min_value=0,
                max_value=2000,
                value=248
            )

            engine_cylinders = st.selectbox(
                "Engine Cylinders",
                [0, 3, 4, 5, 6, 8, 10, 12, 16],
                index=2
            )

            number_of_doors = st.selectbox(
                "Number of Doors",
                [2, 3, 4]
            )

            popularity = st.number_input(
                "Popularity",
                min_value=0,
                value=2000
            )

        with col2:

            engine_fuel_type = st.selectbox(
                "Fuel Type",
                [
                    "regular unleaded",
                    "premium unleaded (required)",
                    "premium unleaded (recommended)",
                    "flex-fuel (unleaded/E85)",
                    "diesel",
                    "electric",
                    "natural gas"
                ]
            )

            transmission_type = st.selectbox(
                "Transmission",
                ["AUTOMATIC", "MANUAL", "AUTOMATED_MANUAL", "DIRECT_DRIVE"]
            )

            driven_wheels = st.selectbox(
                "Driven Wheels",
                [
                    "front wheel drive",
                    "rear wheel drive",
                    "all wheel drive",
                    "four wheel drive"
                ]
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
                    "SUV",
                    "Coupe",
                    "Convertible",
                    "Hatchback",
                    "Wagon",
                    "Pickup",
                    "Van",
                    "Cargo Van",
                    "Passenger Van",
                    "2dr Hatchback",
                    "4dr Hatchback"
                ]
            )

            highway_mpg = st.number_input(
                "Highway MPG",
                min_value=0,
                max_value=150,
                value=29
            )

            city_mpg = st.number_input(
                "City MPG",
                min_value=0,
                max_value=150,
                value=22
            )

        submitted = st.form_submit_button(
            "🚀 Predict Car Price",
            use_container_width=True
        )

    if submitted:

        if not make.strip() or not model.strip():
            st.error("Please enter both car make and model.")

        else:

            car_details = {
                "make": make.strip(),
                "model": model.strip(),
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

                predicted_price = predict_car_price(car_details)

                st.markdown("---")
                st.subheader("🎉 Prediction Result")

                st.metric(
                    "Estimated Manufacturer Suggested Retail Price",
                    f"${predicted_price:,.2f}"
                )

                st.caption(
                    "This is a machine learning estimate, not an official dealer quote."
                )

            except Exception as e:
                st.error(f"Prediction failed: {e}")


# --------------------------------------------------
# DATA INSIGHTS PAGE
# --------------------------------------------------

elif page == "📊 Data Insights":

    st.subheader("Explore the Car Dataset")

    try:

        df = load_car_data()

        col1, col2, col3 = st.columns(3)

        col1.metric("Total Records", f"{len(df):,}")
        col2.metric("Car Manufacturers", df["make"].nunique())
        col3.metric("Average Car Price", f"${df['msrp'].mean():,.0f}")

        st.markdown("---")

        st.markdown("### 1. MSRP Distribution")

        fig1 = px.histogram(
            df,
            x="msrp",
            nbins=50,
            title="Distribution of Car Prices",
            labels={"msrp": "MSRP (USD)"},
            color_discrete_sequence=["#9575CD"]
        )

        fig1.update_layout(
            template="plotly_dark" if st.session_state.dark_mode else "plotly_white",
            xaxis_title="MSRP (USD)",
            yaxis_title="Number of Cars"
        )

        st.plotly_chart(fig1, use_container_width=True)

        st.markdown("### 2. Top 10 Car Manufacturers")

        top_makes = (
            df["make"].value_counts()
            .head(10)
            .reset_index()
        )

        top_makes.columns = ["make", "count"]

        fig2 = px.bar(
            top_makes,
            x="make",
            y="count",
            title="Top Manufacturers by Number of Records",
            color="count",
            color_continuous_scale="Purples"
        )

        fig2.update_layout(
            template="plotly_dark" if st.session_state.dark_mode else "plotly_white"
        )

        st.plotly_chart(fig2, use_container_width=True)

        st.markdown("### 3. Horsepower vs Car Price")

        fig3 = px.scatter(
            df,
            x="engine_hp",
            y="msrp",
            color="vehicle_size",
            hover_data=["make", "model"],
            title="Engine Horsepower vs MSRP",
            labels={
                "engine_hp": "Engine HP",
                "msrp": "MSRP (USD)"
            }
        )

        fig3.update_layout(
            template="plotly_dark" if st.session_state.dark_mode else "plotly_white"
        )

        st.plotly_chart(fig3, use_container_width=True)

        st.markdown("### 4. Average Price by Vehicle Style")

        style_prices = (
            df.groupby("vehicle_style", dropna=True)["msrp"]
            .mean()
            .sort_values(ascending=False)
            .head(10)
            .reset_index()
        )

        fig4 = px.bar(
            style_prices,
            x="msrp",
            y="vehicle_style",
            orientation="h",
            title="Average MSRP by Vehicle Style",
            color="msrp",
            color_continuous_scale="Purples"
        )

        fig4.update_layout(
            template="plotly_dark" if st.session_state.dark_mode else "plotly_white",
            yaxis_title="Vehicle Style",
            xaxis_title="Average MSRP (USD)"
        )

        st.plotly_chart(fig4, use_container_width=True)

        st.markdown("### 5. Numerical Feature Correlation")

        numeric_df = df.select_dtypes(include=np.number)

        correlation = numeric_df.corr()

        fig5 = px.imshow(
            correlation,
            text_auto=".2f",
            color_continuous_scale="RdBu_r",
            title="Correlation Heatmap"
        )

        fig5.update_layout(
            template="plotly_dark" if st.session_state.dark_mode else "plotly_white"
        )

        st.plotly_chart(fig5, use_container_width=True)

        st.markdown("### Dataset Preview")

        st.dataframe(df.head(20), use_container_width=True)

    except Exception as e:
        st.error(f"Could not load data insights: {e}")


# --------------------------------------------------
# MODEL PERFORMANCE PAGE
# --------------------------------------------------

elif page == "🧠 Model Performance":

    st.subheader("Machine Learning Model Evaluation")

    try:

        comparison = load_model_comparison()
        results = load_prediction_results()

        # Standardize comparison column names
        comparison.columns = comparison.columns.str.strip()

        st.markdown("### 1. Model Comparison")

        best_row = comparison.loc[comparison["R2"].idxmax()]

        c1, c2, c3 = st.columns(3)

        c1.metric("Best Model", best_row["Model"])
        c2.metric("Best R²", f"{best_row['R2']:.4f}")
        c3.metric("Best MAE", f"${best_row['MAE']:,.2f}")

        st.dataframe(
            comparison.sort_values("R2", ascending=False),
            use_container_width=True,
            hide_index=True
        )

        st.markdown("### 2. MAE Comparison")

        fig1 = px.bar(
            comparison,
            x="Model",
            y="MAE",
            color="Model",
            title="Mean Absolute Error (Lower is Better)",
            labels={"MAE": "MAE (USD)"}
        )

        fig1.update_layout(
            template="plotly_dark" if st.session_state.dark_mode else "plotly_white",
            showlegend=False
        )

        st.plotly_chart(fig1, use_container_width=True)

        st.markdown("### 3. R² Score Comparison")

        fig2 = px.bar(
            comparison,
            x="Model",
            y="R2",
            color="Model",
            title="R² Score (Higher is Better)"
        )

        fig2.update_layout(
            template="plotly_dark" if st.session_state.dark_mode else "plotly_white",
            showlegend=False,
            yaxis_range=[0, 1]
        )

        st.plotly_chart(fig2, use_container_width=True)

        st.markdown("---")
        st.markdown("### 4. Actual vs Predicted Prices")

        fig3 = px.scatter(
            results,
            x="Actual Price",
            y="Predicted Price",
            title="Actual Price vs Predicted Price",
            opacity=0.6
        )

        min_value = min(
            results["Actual Price"].min(),
            results["Predicted Price"].min()
        )

        max_value = max(
            results["Actual Price"].max(),
            results["Predicted Price"].max()
        )

        fig3.add_trace(
            go.Scatter(
                x=[min_value, max_value],
                y=[min_value, max_value],
                mode="lines",
                name="Perfect Prediction",
                line=dict(color="red", dash="dash")
            )
        )

        fig3.update_layout(
            template="plotly_dark" if st.session_state.dark_mode else "plotly_white",
            xaxis_title="Actual Price (USD)",
            yaxis_title="Predicted Price (USD)"
        )

        st.plotly_chart(fig3, use_container_width=True)

        st.markdown("### 5. Prediction Error Distribution")

        fig4 = px.histogram(
            results,
            x="Error",
            nbins=50,
            title="Distribution of Prediction Errors",
            color_discrete_sequence=["#9575CD"]
        )

        fig4.update_layout(
            template="plotly_dark" if st.session_state.dark_mode else "plotly_white",
            xaxis_title="Prediction Error (USD)",
            yaxis_title="Number of Cars"
        )

        st.plotly_chart(fig4, use_container_width=True)

        st.markdown("### 6. Feature Importance")

        try:

            model = load_saved_model()

            preprocessor = model.named_steps["preprocessor"]
            decision_tree = model.named_steps["model"]

            feature_names = preprocessor.get_feature_names_out()
            importance = decision_tree.feature_importances_

            feature_df = pd.DataFrame({
                "Feature": feature_names,
                "Importance": importance
            })

            feature_df = (
                feature_df.sort_values(
                    "Importance",
                    ascending=False
                )
                .head(15)
            )

            fig5 = px.bar(
                feature_df.sort_values("Importance"),
                x="Importance",
                y="Feature",
                orientation="h",
                title="Top 15 Important Features",
                color="Importance",
                color_continuous_scale="Purples"
            )

            fig5.update_layout(
                template="plotly_dark" if st.session_state.dark_mode else "plotly_white"
            )

            st.plotly_chart(fig5, use_container_width=True)

        except Exception as e:

            st.info(
                "Feature importance could not be extracted from the saved model: "
                + str(e)
            )

        st.markdown("### 7. Prediction Results Preview")

        st.dataframe(
            results.head(20),
            use_container_width=True
        )

        st.success(
            "The Decision Tree Regressor was selected as the final "
            "optimized regression model."
        )

    except Exception as e:

        st.error(f"Could not load model performance files: {e}")


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.markdown("---")

st.markdown(
    "<center>Car Price Prediction System | "
    "Python • Scikit-learn • Streamlit</center>",
    unsafe_allow_html=True
)

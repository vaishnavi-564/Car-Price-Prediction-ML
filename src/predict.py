
import joblib
import pandas as pd

from pathlib import Path
from src.preprocessing import create_features

# Find project folder
BASE_DIR = Path(__file__).resolve().parent.parent

# Model location
MODEL_PATH = BASE_DIR / "models" / "model.pkl"


# Load trained model
def load_model():

    model = joblib.load(MODEL_PATH)

    return model


# Predict car price
def predict_car_price(car_details):

    # Load model
    model = load_model()

    # Convert input into DataFrame
    input_df = pd.DataFrame([car_details])

    # Create engineered features
    input_df = create_features(input_df)

    # Match training feature order
    input_df = input_df[model.feature_names_in_]

    # Generate prediction
    prediction = model.predict(input_df)[0]

    return round(float(prediction), 2)


import pandas as pd
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.tree import DecisionTreeRegressor

from preprocessing import create_features

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "car_MSRP.csv"
MODEL_PATH = BASE_DIR / "models" / "model.pkl"

# Load dataset
df = pd.read_csv(DATA_PATH)

# Standardize column names
df.columns = (
    df.columns
    .str.strip()
    .str.lower()
    .str.replace(" ", "_")
)

# Remove duplicate records
df = df.drop_duplicates()

# Separate features and target
X = df.drop(columns=["msrp"])
y = df["msrp"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# Feature engineering
X_train = create_features(X_train)
X_test = create_features(X_test)

# Identify columns
numeric_features = [
    "year",
    "engine_hp",
    "engine_cylinders",
    "number_of_doors",
    "highway_mpg",
    "city_mpg",
    "popularity",
    "car_age",
    "average_mpg",
    "hp_per_cylinder"
]

categorical_features = [
    "make",
    "model",
    "engine_fuel_type",
    "transmission_type",
    "driven_wheels",
    "market_category",
    "vehicle_size",
    "vehicle_style"
]

# Numeric preprocessing
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# Categorical preprocessing
categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# Combine preprocessing
preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])

# Create complete ML pipeline
model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", DecisionTreeRegressor(
        max_depth=25,
        min_samples_split=2,
        min_samples_leaf=1,
        max_features=None,
        random_state=42
    ))
])

# Train model
model.fit(X_train, y_train)

# Save trained pipeline
joblib.dump(model, MODEL_PATH)

print("Model training completed!")
print("Model saved successfully!")
print("Training records:", len(X_train))
print("Testing records:", len(X_test))



import pandas as pd
import numpy as np

CURRENT_YEAR = 2026

def create_features(df):

    df = df.copy()

    # Handle suspicious highway MPG values
    df.loc[df["highway_mpg"] > 100, "highway_mpg"] = np.nan

    # Calculate car age
    df["car_age"] = CURRENT_YEAR - df["year"]

    # Calculate average MPG
    df["average_mpg"] = (
        df["highway_mpg"] + df["city_mpg"]
    ) / 2

    # Calculate horsepower per cylinder
    df["hp_per_cylinder"] = (
        df["engine_hp"] /
        df["engine_cylinders"].replace(0, np.nan)
    )

    return df

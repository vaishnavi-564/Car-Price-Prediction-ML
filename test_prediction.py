
from src.predict import predict_car_price

# Audi A6 test details
car_details = {
    "make": "Audi",
    "model": "A6",
    "year": 2020,
    "engine_fuel_type": "premium unleaded (required)",
    "engine_hp": 248,
    "engine_cylinders": 4,
    "transmission_type": "AUTOMATIC",
    "driven_wheels": "all wheel drive",
    "number_of_doors": 4,
    "market_category": "Luxury,Performance",
    "vehicle_size": "Midsize",
    "vehicle_style": "Sedan",
    "highway_mpg": 29,
    "city_mpg": 22,
    "popularity": 2000
}

# Generate prediction
predicted_price = predict_car_price(car_details)

print("Car: Audi A6")
print("Predicted Price: $", predicted_price)

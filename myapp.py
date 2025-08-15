# app.py
from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd

# Load your trained model and feature columns
MODEL_PATH = "dynamic_price_model.pkl"
COLUMNS_PATH = "model_column.pkl"

model = joblib.load(MODEL_PATH)
feature_columns = joblib.load(COLUMNS_PATH)

app = FastAPI(title="Dynamic Pricing API")

# Input schema for prediction
class PriceRequest(BaseModel):
    costing: float
    demand_level: str          # "Low", "Medium", "High"
    stock_availability: str    # "In Stock", "Low Stock", "Out of Stock"
    installation_cost: float
    customer_type: str         # "Corporate", "Enterprise", etc.
    est_competitor_cost: float
    comp_markup: float = 25.0  # optional, default 25%
    our_min_margin: float = 15.0 # optional, default 15%

@app.get("/")
def home():
    return {"message": "Dynamic Pricing API is running"}

@app.post("/predict")
def predict_price(request: PriceRequest):
    # Convert request to dataframe
    input_df = pd.DataFrame([{
        "costing": request.costing,
        "Demand_Level": request.demand_level,
        "Stock_Availability": request.stock_availability,
        "Installation_Cost": request.installation_cost,
        "Customer_Type": request.customer_type,
        "est_competitor_cost": request.est_competitor_cost
    }])

    # One-hot encode and align columns
    input_encoded = pd.get_dummies(input_df, drop_first=True)
    input_encoded = input_encoded.reindex(columns=feature_columns, fill_value=0)

    # Model prediction
    base_price = model.predict(input_encoded)[0]
    competitor_price = request.est_competitor_cost * (1 + request.comp_markup / 100)
    our_min_price = request.costing * (1 + request.our_min_margin / 100)
    competitive_price = min(base_price, competitor_price * 0.95)
    competitive_price = max(competitive_price, our_min_price)
    competitive_margin = (competitive_price - request.costing) / competitive_price * 100

    return {
        "base_price": round(float(base_price), 2),
        "recommended_price": round(float(competitive_price), 2),
        "profit_margin_percent": round(float(competitive_margin), 2),
        "competitor_price": round(float(competitor_price), 2)
    }

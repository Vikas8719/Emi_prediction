from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import numpy as np
import joblib

# -------------------
# Load model & columns
# -------------------
model = joblib.load("xgboost_model.pkl")
feature_columns = joblib.load("feature_columns.pkl")

app = FastAPI(title="EMI XGBoost API", version="0.1.0")

# -------------------
# Input Schema
# -------------------
class EMIInput(BaseModel):
    age: int
    gender: int
    marital_status: int
    monthly_salary: int
    years_of_employment: int
    monthly_rent: int
    family_size: int
    dependents: int
    school_fees: int
    college_fees: int
    travel_expenses: int
    groceries_utilities: int
    other_monthly_expenses: int
    existing_loans: int
    current_emi_amount: int
    credit_score: int
    bank_balance: int
    emergency_fund: int
    requested_amount: int
    requested_tenure: int
    max_monthly_emi: int

    education: int
    employment_type: int
    company_type: int
    house_type: int
    emi_scenario: int


# -------------------
# Health check
# -------------------
@app.get("/")
def health():
    return {"status": "ok"}


# -------------------
# Prediction API
# -------------------
@app.post("/predict")
def predict(data: EMIInput):
    try:
        # JSON → DataFrame
        df = pd.DataFrame([data.model_dump()])

        # Convert encoded categories to string labels (same as training)
        df["education"] = df["education"].map({
            0: "High School",
            1: "Post Graduate",
            2: "Professional"
        })

        df["employment_type"] = df["employment_type"].map({
            0: "Private",
            1: "Self-employed"
        })

        df["company_type"] = df["company_type"].map({
            0: "MNC",
            1: "Mid-size",
            2: "Small",
            3: "Startup"
        })

        df["house_type"] = df["house_type"].map({
            0: "Own",
            1: "Rented"
        })

        df["emi_scenario"] = df["emi_scenario"].map({
            0: "Education EMI",
            1: "Home Appliances EMI",
            2: "Personal Loan EMI",
            3: "Vehicle EMI"
        })

        # One-hot encoding (EXACTLY like training)
        df = pd.get_dummies(
            df,
            columns=[
                "education",
                "employment_type",
                "company_type",
                "house_type",
                "emi_scenario"
            ]
        )

        # Add missing columns
        for col in feature_columns:
            if col not in df.columns:
                df[col] = 0

        # Keep correct order
        df = df[feature_columns]

        # Predict
        prediction = model.predict(df.values)

        return {
            "prediction": float(prediction[0])
        }

    except Exception as e:
        return {
            "error": "Prediction failed",
            "details": str(e)
        }

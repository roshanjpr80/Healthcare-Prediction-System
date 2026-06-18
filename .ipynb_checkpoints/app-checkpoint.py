from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import numpy as np
import joblib
import uvicorn

# =====================================================
# Load Model Files
# =====================================================

model = joblib.load(
    "health_prediction_model.pkl"
)

feature_names = joblib.load(
    "feature_names.pkl"
)

# =====================================================
# FastAPI App
# =====================================================

app = FastAPI(
    title="Healthcare Prediction API",
    description="Predict Patient Health Risk",
    version="1.0.0"
)

# =====================================================
# Input Schema
# =====================================================

class PatientData(BaseModel):

    Age: int

    BMI: float

    Blood_Pressure: float

    Cholesterol: float

    Glucose_Level: float

    Heart_Rate: float

    Sleep_Hours: float

    Exercise_Hours: float

    Water_Intake: float

    Stress_Level: float

    Smoking: int

    Alcohol: int

    Diet: int

    MentalHealth: int

    PhysicalActivity: int

    MedicalHistory: int

    Allergies: int

    Diet_Type__Vegan: int

    Diet_Type__Vegetarian: int

    Blood_Group_AB: int

    Blood_Group_B: int

    Blood_Group_O: int

# =====================================================
# Feature Engineering
# =====================================================

def create_features(df):

    df = df.copy()

    # BMI Category

    df["BMI_Category"] = pd.cut(
        df["BMI"],
        bins=[0,18.5,25,30,100],
        labels=[0,1,2,3]
    ).astype(int)

    # Age Group

    df["Age_Group"] = pd.cut(
        df["Age"],
        bins=[0,20,40,60,100],
        labels=[0,1,2,3]
    ).astype(int)

    # Risk Features

    df["BMI_Risk"] = np.where(
        df["BMI"] >= 30,
        1,
        0
    )

    df["BP_Risk"] = np.where(
        df["Blood_Pressure"] >= 140,
        1,
        0
    )

    df["Cholesterol_Risk"] = np.where(
        df["Cholesterol"] >= 240,
        1,
        0
    )

    df["Glucose_Risk"] = np.where(
        df["Glucose_Level"] >= 126,
        1,
        0
    )

    # Lifestyle

    df["Lifestyle_Score"] = (

        df["Exercise_Hours"]

        + df["Sleep_Hours"]

        + df["Water_Intake"]
    )

    # Health Risk Score

    df["Health_Risk_Score"] = (

        df["BMI_Risk"]

        + df["BP_Risk"]

        + df["Cholesterol_Risk"]

        + df["Glucose_Risk"]
    )

    # Stress Ratio

    df["Stress_Exercise_Ratio"] = (

        df["Stress_Level"]

        /

        (df["Exercise_Hours"] + 1)
    )

    # Sleep Quality

    df["Sleep_Quality"] = (

        df["Sleep_Hours"]

        *

        (10 - df["Stress_Level"])
    )

    # Heart Health

    df["Heart_Health_Score"] = (

        df["Heart_Rate"]

        +

        df["Blood_Pressure"]
    )

    # Metabolic Score

    df["Metabolic_Score"] = (

        df["BMI"]

        +

        df["Cholesterol"]

        +

        df["Glucose_Level"]
    )

    # Exercise Category

    df["Exercise_Category"] = pd.cut(

        df["Exercise_Hours"],

        bins=[0,2,5,10,50],

        labels=[0,1,2,3]

    ).astype(int)

    # Water Category

    df["Water_Category"] = pd.cut(

        df["Water_Intake"],

        bins=[0,2,4,6,20],

        labels=[0,1,2,3]

    ).astype(int)

    # Wellness Score

    df["Wellness_Score"] = (

        df["Lifestyle_Score"]

        - df["Stress_Level"]

        - df["Health_Risk_Score"]
    )

    return df

# =====================================================
# Home Route
# =====================================================

@app.get("/")
def home():

    return {
        "message":
        "Healthcare Prediction API Running Successfully"
    }

# =====================================================
# Health Check
# =====================================================

@app.get("/health")

def health():

    return {
        "status": "OK"
    }

# =====================================================
# Prediction Route
# =====================================================

@app.post("/predict")

def predict(data: PatientData):

    try:

        input_dict = data.dict()

        input_df = pd.DataFrame(
            [input_dict]
        )

        input_df = create_features(
            input_df
        )

        input_df = input_df[
            feature_names
        ]

        prediction = model.predict(
            input_df
        )[0]

        probability = (
            model.predict_proba(
                input_df
            )[0][1]
        )

        risk_percentage = round(
            probability * 100,
            2
        )

        if risk_percentage < 30:

            risk_level = "Low Risk"

        elif risk_percentage < 60:

            risk_level = "Moderate Risk"

        else:

            risk_level = "High Risk"

        return {

            "prediction":
            int(prediction),

            "risk_probability":
            risk_percentage,

            "risk_level":
            risk_level
        }

    except Exception as e:

        return {
            "error":
            str(e)
        }

# =====================================================
# Run Server
# =====================================================

if __name__ == "__main__":

    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )
import logging
import joblib
import pandas as pd

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

# ==================================================
# Logging
# ==================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger(__name__)

# ==================================================
# FastAPI App
# ==================================================

app = FastAPI(
    title="Health Prediction API",
    description="Health Risk Prediction System",
    version="1.0.0"
)

# ==================================================
# Load Model
# ==================================================

try:
    model = joblib.load("health_prediction_model.pkl")
    logger.info("Model Loaded Successfully")

except Exception as e:
    logger.error(f"Model Loading Error: {e}")
    raise e


# ==================================================
# Request Schema
# ==================================================

class HealthRequest(BaseModel):

    Age: float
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


# ==================================================
# Feature Engineering
# ==================================================

def create_features(df):

    # BMI Category
    df["BMI_Category"] = pd.cut(
        df["BMI"],
        bins=[0, 18.5, 25, 30, 100],
        labels=[0, 1, 2, 3]
    ).astype(int)

    # Age Group
    df["Age_Group"] = pd.cut(
        df["Age"],
        bins=[0, 30, 45, 60, 100],
        labels=[0, 1, 2, 3]
    ).astype(int)

    # Risk Features

    df["BMI_Risk"] = (
        df["BMI"] > 30
    ).astype(int)

    df["BP_Risk"] = (
        df["Blood_Pressure"] > 140
    ).astype(int)

    df["Cholesterol_Risk"] = (
        df["Cholesterol"] > 240
    ).astype(int)

    df["Glucose_Risk"] = (
        df["Glucose_Level"] > 126
    ).astype(int)

    # Health Risk Score

    df["Health_Risk_Score"] = (

        df["BMI_Risk"] +

        df["BP_Risk"] +

        df["Cholesterol_Risk"] +

        df["Glucose_Risk"]
    )

    # Lifestyle Score

    df["Lifestyle_Score"] = (

        df["Exercise_Hours"] +

        df["Water_Intake"] -

        df["Stress_Level"]
    )

    # Stress Exercise Ratio

    df["Stress_Exercise_Ratio"] = (

        df["Stress_Level"] /

        (df["Exercise_Hours"] + 1)
    )

    # Sleep Quality

    df["Sleep_Quality"] = (

        (df["Sleep_Hours"] >= 7)

        &

        (df["Sleep_Hours"] <= 9)

    ).astype(int)

    # Heart Health Score

    df["Heart_Health_Score"] = (

        df["Blood_Pressure"] +

        df["Cholesterol"] +

        df["Heart_Rate"]
    )

    # Metabolic Score

    df["Metabolic_Score"] = (

        df["BMI"] +

        df["Glucose_Level"] +

        df["Cholesterol"]
    )

    # Exercise Category

    df["Exercise_Category"] = pd.cut(

        df["Exercise_Hours"],

        bins=[-1, 1, 3, 10],

        labels=[0, 1, 2]

    ).astype(int)

    # Water Category

    df["Water_Category"] = pd.cut(

        df["Water_Intake"],

        bins=[0, 2, 3, 10],

        labels=[0, 1, 2]

    ).astype(int)

    # Wellness Score

    df["Wellness_Score"] = (

        df["Lifestyle_Score"] +

        df["Sleep_Quality"]
    )

    return df


# ==================================================
# Home
# ==================================================

@app.get("/")
def home():

    return {
        "message": "Health Prediction API Running",
        "status": "success"
    }


# ==================================================
# Health Check
# ==================================================

@app.get("/health")
def health():

    return {
        "status": "healthy"
    }


# ==================================================
# Prediction Endpoint
# ==================================================

@app.post("/predict")
def predict(data: HealthRequest):

    try:

        input_df = pd.DataFrame(
            [data.model_dump()]
        )

        input_df = create_features(
            input_df
        )

        prediction = model.predict(
            input_df
        )[0]

        result = {
            "prediction": int(prediction)
        }

        if hasattr(
            model,
            "predict_proba"
        ):

            probs = model.predict_proba(
                input_df
            )[0]

            result["probability"] = {

                "class_0":
                round(
                    float(probs[0]),
                    4
                ),

                "class_1":
                round(
                    float(probs[1]),
                    4
                )
            }

        return result

    except Exception as e:

        logger.error(str(e))

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )


# ==================================================
# Run Server
# ==================================================

if __name__ == "__main__":

    import uvicorn

    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )
import __main__
from log_transformer import log_transform

__main__.log_transform = log_transform

from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import joblib
import logging

# Load model at startup
model = joblib.load("churn_xgb_pipeline.joblib")

app = FastAPI(title="Bank Term Deposit Predictor")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# Input Schema 
class ClientData(BaseModel):
    age: int
    job: str
    marital: str
    education: str
    default: int
    balance: int
    housing: int
    loan: int
    contact: str
    day: int
    month: str
    campaign: int
    pdays: int
    previous: int
    poutcome: str


# Prediction Endpoint
@app.post("/predict")
def predict(data: ClientData):
    # Convert request to DataFrame 
    df = pd.DataFrame([data.model_dump()])

    # Predict
    pred = model.predict(df)[0]
    logger.info(f"Predicted value: {pred}")   
    proba = model.predict_proba(df)[0][1]
    logger.info(f"Predicted probablity: {proba}") 


    # Threshold we are using is 0.14 to predict yes or no values
    result = "yes" if proba >= 0.14 else "no"

    return {
        "subscribe_term_deposit": result
    }

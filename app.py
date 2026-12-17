
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import pandas as pd
import joblib

# Initialize FastAPI
app = FastAPI(
    title="Loan Approval Prediction API",
    description="Logistic Regression based Loan Approval Prediction",
    version="1.0.0"
)

# Load trained model
model = joblib.load("trained_model.pkl")


# Input schema
class LoanApplication(BaseModel):

    Gender: str = Field(examples=["Male"])
    Married: str = Field(examples=["Yes"])
    Dependents: str = Field(examples=["0"])
    Education: str = Field(examples=["Graduate"])
    Self_Employed: str = Field(examples=["No"])

    ApplicantIncome: float = Field(examples=[5000])
    CoapplicantIncome: float = Field(examples=[2000])
    LoanAmount: float = Field(examples=[150])
    Loan_Amount_Term: float = Field(examples=[360])
    Credit_History: float = Field(examples=[1])

    Property_Area: str = Field(examples=["Urban"])


# Home endpoint
@app.get("/")
def home():
    return {
        "message": "Loan Approval Prediction API is running",
        "docs": "/docs"
    }


# Prediction endpoint
@app.post("/predict")
def predict_loan(data: LoanApplication):

    try:

        # Convert input into DataFrame
        input_data = pd.DataFrame([data.model_dump()])

        # Prediction
        prediction = model.predict(input_data)[0]

        # Probability
        probabilities = model.predict_proba(input_data)[0]

        classes = list(model.classes_)

        # Support numeric 0/1 or string N/Y target labels
        positive_class = next(
            (c for c in classes if str(c).upper() in ["1", "Y"]),
            None
        )

        if positive_class is None:
            raise ValueError("Could not identify the approved class.")

        positive_index = classes.index(positive_class)
        approval_probability = float(probabilities[positive_index])

        # Convert prediction to readable output
        if str(prediction).upper() in ["1", "Y"]:
            status = "Approved"
        else:
            status = "Rejected"

        return {
            "prediction": status,
            "loan_status": str(prediction),
            "approval_probability": round(
                approval_probability * 100, 2
            ),
            "message": "Prediction completed successfully"
        }

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )

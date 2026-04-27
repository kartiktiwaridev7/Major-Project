# pip install fastapi uvicorn pydantic scikit-learn pandas
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pickle
import pandas as pd

app = FastAPI()

# Enable CORS so your vanilla JS frontend can communicate with this backend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # In production, restrict this to your frontend domain
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load your pre-trained model on startup
try:
    with open("heart_model.pkl", "rb") as f:
        model = pickle.load(f)
except FileNotFoundError:
    print("Error: 'heart_model.pkl' not found. Make sure it is in the same directory as api.py")
    model = None

# Define the exact structure of the incoming JSON payload from your frontend
class HeartData(BaseModel):
    trestbps: float  # Resting Blood Pressure
    chol: float      # Serum Cholesterol
    fbs: int         # Fasting Blood Sugar
    restecg: int     # Resting ECG
    thalach: float   # Max Heart Rate
    oldpeak: float   # ST Depression
    slope: int       # Slope of Peak Exercise
    ca: int          # Major Vessels
    thal: int        # Thalassemia Type

@app.post("/predict")
def predict_heart_risk(data: HeartData):
    if model is None:
        raise HTTPException(status_code=500, detail="Model file not loaded on server.")

    try:
        # Convert incoming JSON data to a dictionary, then to a Pandas DataFrame
        # This format matches what Scikit-Learn models expect
        input_dict = data.dict()
        input_df = pd.DataFrame([input_dict])
        
        # Make the prediction
        prediction = model.predict(input_df)[0]
        
        # Calculate probability (assuming your model supports predict_proba, like Random Forest or Logistic Regression)
        try:
            probability = model.predict_proba(input_df)[0][1] * 100
        except AttributeError:
            # Fallback if the model type doesn't support probability
            probability = 100.0 if prediction == 1 else 0.0
        
        # Format the result
        status = "High Risk" if prediction == 1 else "Low Risk"
        
        return {
            "risk_status": status,
            "risk_probability": round(probability, 2)
        }
        
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

# To run this server, type this in your VS Code terminal:
# uvicorn api:app --reload
import os
import json
import pandas as pd
import numpy as np
import joblib
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

# Initialize FastAPI app
app = FastAPI(
    title="Iris Flower Classification API",
    description="API for predicting Iris species based on sepal and petal measurements.",
    version="1.0.0"
)

# Define request schema
class IrisRequest(BaseModel):
    sepal_length: float = Field(..., description="Sepal length in cm", ge=0.1, le=10.0)
    sepal_width: float = Field(..., description="Sepal width in cm", ge=0.1, le=10.0)
    petal_length: float = Field(..., description="Petal length in cm", ge=0.1, le=10.0)
    petal_width: float = Field(..., description="Petal width in cm", ge=0.1, le=10.0)

# Global variables for model, scaler, and metadata
model = None
scaler = None
metadata = None

@app.on_event("startup")
def load_resources():
    global model, scaler, metadata
    
    model_path = "models/iris_model.joblib"
    scaler_path = "models/scaler.joblib"
    metadata_path = "models/metadata.json"
    
    if not os.path.exists(model_path) or not os.path.exists(scaler_path):
        print("Warning: Model or Scaler not found. Please run src/train.py first.")
        return
        
    try:
        model = joblib.load(model_path)
        scaler = joblib.load(scaler_path)
        
        with open(metadata_path, "r") as f:
            metadata = json.load(f)
            
        print("Model, scaler, and metadata loaded successfully.")
    except Exception as e:
        print(f"Error loading resources: {e}")

@app.get("/api/model-info")
def get_model_info():
    """Returns training details and evaluation metrics of the trained model."""
    if metadata is None:
        raise HTTPException(status_code=503, detail="Model metadata not loaded. Train the model first.")
    return metadata

@app.get("/api/dataset")
def get_dataset():
    """Returns the Iris dataset points for visualization."""
    csv_path = "data/iris.csv"
    if not os.path.exists(csv_path):
        raise HTTPException(status_code=404, detail="Dataset CSV not found. Train the model first.")
        
    try:
        df = pd.read_csv(csv_path)
        # Convert df to dictionary of records
        records = df.to_dict(orient="records")
        return {"data": records}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error reading dataset: {e}")

@app.post("/api/predict")
def predict(features: IrisRequest):
    """Predicts the Iris species based on input features and returns probability distributions."""
    global model, scaler, metadata
    
    if model is None or scaler is None or metadata is None:
        raise HTTPException(
            status_code=530, 
            detail="Model resources not loaded. Please run src/train.py and restart the server."
        )
        
    try:
        # Prepare input data shape (1, 4)
        input_data = np.array([[
            features.sepal_length,
            features.sepal_width,
            features.petal_length,
            features.petal_width
        ]])
        
        # Scale features
        scaled_data = scaler.transform(input_data)
        
        # Predict species class
        prediction = int(model.predict(scaled_data)[0])
        predicted_species = metadata["target_names"][prediction]
        
        # Get probability distributions
        probabilities = model.predict_proba(scaled_data)[0].tolist()
        prob_dist = {
            metadata["target_names"][i]: float(prob) 
            for i, prob in enumerate(probabilities)
        }
        
        return {
            "prediction": prediction,
            "species": predicted_species,
            "probabilities": prob_dist,
            "input_features": {
                "sepal_length": features.sepal_length,
                "sepal_width": features.sepal_width,
                "petal_length": features.petal_length,
                "petal_width": features.petal_width
            }
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {e}")

# Serve frontend static files
static_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "static")
if os.path.exists(static_dir):
    app.mount("/", StaticFiles(directory=static_dir, html=True), name="static")
else:
    print(f"Warning: Static directory '{static_dir}' not found. UI will not be served.")

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import pandas as pd
from pycaret.regression import load_model as load_reg_model, predict_model as predict_reg_model
from pycaret.classification import load_model as load_clf_model, predict_model as predict_clf_model
import warnings
from ec_prediction_model.predict_ec import predict_ec_func as predict_ec


# Load Potability Model 
try:
    potability_pipeline = load_clf_model('potability_model/Potability_model')
    print("Potability model ('Potability_model.pkl') loaded successfully.")
except Exception as e:
    print(f"Error loading potability model 'Potability_model.pkl'.")
    print(f"Error: {e}")
    potability_pipeline = None

# Suppress warnings
warnings.filterwarnings("ignore")

app = FastAPI(
    title="Water Quality API",
    description="API for predicting Water Potability and Electric Conductivity."
)

# Pydantic Models for Input Validation
class EcInput(BaseModel):
    """Input features for EC prediction."""
    sal_b: int = Field(..., alias='Sal-B', description="Year")
    mah_b: int = Field(..., alias='Mah-B', description="Month")
    debi: float = Field(..., description="Water Discharge")
    river: str = Field(..., description="Name of the river (in Farsi)")
    station: str = Field(..., description="Name of the station (in Farsi)")

class EcResponse(BaseModel):
    """Response for EC prediction."""
    predicted_ec: float

class PotabilityInput(BaseModel):
    """Input features for Potability prediction (standard Kaggle dataset)."""
    ph: float
    Hardness: float
    Solids: float
    Chloramines: float
    Sulfate: float
    Conductivity: float
    Organic_carbon: float
    Trihalomethanes: float
    Turbidity: float

class PotabilityResponse(BaseModel):
    """Response for potability prediction."""
    prediction_label: int = Field(..., description="1 for Potable, 0 for Not Potable")
    prediction_score: float = Field(..., description="Confidence score (probability)")

# API Endpoints

@app.post("/predict/ec", response_model=EcResponse)
async def predict_ec_api(data: EcInput):
    """
    Predicts Electric Conductivity (Ec) based on environmental factors.
    """
    if predict_ec is None:
        raise HTTPException(status_code=500, detail="EC prediction model is not loaded.")
    
    try:
        # Convert Pydantic model to dict, using aliases
        input_data_dict = data.model_dump(by_alias=True)
        
        # Call your imported function
        prediction = predict_ec(input_data_dict)
        
        if prediction is None:
            raise HTTPException(status_code=500, detail="Error during EC prediction.")
            
        return EcResponse(predicted_ec=prediction)
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"An error occurred: {str(e)}")

@app.post("/predict/potability", response_model=PotabilityResponse)
async def predict_potability_api(data: PotabilityInput):
    """
    Predicts water potability (1 for Potable, 0 for Not Potable).
    """
    if potability_pipeline is None:
        raise HTTPException(status_code=500, detail="Potability prediction model is not loaded.")
        
    try:
        # Convert Pydantic model to a single-row DataFrame
        input_df = pd.DataFrame([data.model_dump()])
        
        # Use PyCaret's predict_model
        predictions = predict_clf_model(potability_pipeline, data=input_df)
        
        # Extract the label and score probability
        label = predictions['prediction_label'].iloc[0]
        score = predictions['prediction_score'].iloc[0]
        
        return PotabilityResponse(prediction_label=label, prediction_score=score)
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"An error occurred: {str(e)}")

@app.get("/")
async def root():
    return {"message": "Welcome to the Water Quality API. See /docs for endpoints."}
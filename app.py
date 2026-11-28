
import torch

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)


# ==========================================
# 1. FASTAPI INITIALIZATION
# ==========================================

app = FastAPI(
    title="Customer Sentiment Classification API",
    description="DistilBERT sentiment prediction API",
    version="1.0"
)


# ==========================================
# 2. DEVICE CONFIGURATION
# ==========================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ==========================================
# 3. LOAD MODEL AND TOKENIZER ONCE
# ==========================================

MODEL_PATH = "saved_model"

print("Loading DistilBERT model...")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_PATH
)

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_PATH
)

model.to(device)

model.eval()

print("Model loaded successfully!")


# ==========================================
# 4. REQUEST SCHEMA
# ==========================================

class PredictRequest(BaseModel):

    text: str


# ==========================================
# 5. HOME ENDPOINT
# ==========================================

@app.get("/")
def home():

    return {
        "message": "Customer Sentiment API is running"
    }


# ==========================================
# 6. HEALTH ENDPOINT
# ==========================================

@app.get("/health")
def health():

    return {
        "status": "healthy",
        "model": "DistilBERT",
        "device": str(device)
    }


# ==========================================
# 7. PREDICTION ENDPOINT
# ==========================================

@app.post("/predict")
def predict(request: PredictRequest):

    text = request.text.strip()

    # Validate empty input
    if not text:

        raise HTTPException(
            status_code=422,
            detail="Text cannot be empty"
        )

    # Tokenize input
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    )

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    # Model prediction
    with torch.no_grad():

        outputs = model(**inputs)

        probabilities = torch.softmax(
            outputs.logits,
            dim=1
        )

        confidence, predicted_class = torch.max(
            probabilities,
            dim=1
        )

    label_id = predicted_class.item()

    label = (
        "POSITIVE"
        if label_id == 1
        else "NEGATIVE"
    )

    return {
        "text": text,
        "label": label,
        "confidence": round(
            confidence.item(),
            4
        )
    }

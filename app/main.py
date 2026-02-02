"""
FastAPI Application for Model Distillation Pipeline
Provides REST API for text classification inference using the distilled student model.
"""

import os
import sys
import time
from pathlib import Path
from typing import List, Optional
from contextlib import asynccontextmanager

import torch
import numpy as np
from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))
from app.schemas import (
    PredictionRequest,
    PredictionResponse,
    BatchPredictionRequest,
    BatchPredictionResponse,
    HealthResponse,
    ModelInfoResponse,
    ErrorResponse,
)

# Try ONNX Runtime
try:
    import onnxruntime as ort
    ONNX_AVAILABLE = True
except ImportError:
    ONNX_AVAILABLE = False


# Configuration
MODEL_PATH = os.getenv("MODEL_PATH", "models/student")
ONNX_PATH = os.getenv("ONNX_PATH", "models/student/student.onnx")
USE_ONNX = os.getenv("USE_ONNX", "false").lower() == "true"
MAX_LENGTH = int(os.getenv("MAX_LENGTH", "128"))
DEVICE = os.getenv("DEVICE", "cpu")

# Label mappings
LABEL_NAMES = ["negative", "positive"]


class ModelService:
    """Service class for managing model inference."""

    def __init__(self):
        self.model = None
        self.tokenizer = None
        self.onnx_session = None
        self.device = None
        self.model_type = None
        self.is_loaded = False

    def load_model(self):
        """Load the model for inference."""
        global USE_ONNX

        # Try ONNX first if requested
        if USE_ONNX and ONNX_AVAILABLE and os.path.exists(ONNX_PATH):
            self._load_onnx()
        elif os.path.exists(MODEL_PATH):
            self._load_pytorch()
        else:
            raise FileNotFoundError(f"No model found at {MODEL_PATH} or {ONNX_PATH}")

    def _load_pytorch(self):
        """Load PyTorch model."""
        print(f"Loading PyTorch model from {MODEL_PATH}...")
        self.device = torch.device(DEVICE if torch.cuda.is_available() and DEVICE == "cuda" else "cpu")
        self.model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
        self.model.to(self.device)
        self.model.eval()
        self.model_type = "pytorch"
        self.is_loaded = True
        print(f"PyTorch model loaded on {self.device}")

    def _load_onnx(self):
        """Load ONNX model."""
        print(f"Loading ONNX model from {ONNX_PATH}...")

        # Setup providers
        if DEVICE == "cuda" and "CUDAExecutionProvider" in ort.get_available_providers():
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            self.device = "cuda"
        else:
            providers = ["CPUExecutionProvider"]
            self.device = "cpu"

        self.onnx_session = ort.InferenceSession(ONNX_PATH, providers=providers)
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
        self.model_type = "onnx"
        self.is_loaded = True
        print(f"ONNX model loaded with providers: {providers}")

    def predict(self, text: str) -> dict:
        """
        Make a single prediction.

        Args:
            text: Input text

        Returns:
            Prediction dictionary
        """
        if not self.is_loaded:
            raise RuntimeError("Model not loaded")

        # Tokenize
        inputs = self.tokenizer(
            text,
            padding="max_length",
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt" if self.model_type == "pytorch" else "np",
        )

        # Inference
        if self.model_type == "pytorch":
            with torch.no_grad():
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                outputs = self.model(**inputs)
                probs = torch.softmax(outputs.logits, dim=-1).cpu().numpy()[0]
        else:
            ort_inputs = {
                "input_ids": inputs["input_ids"].astype(np.int64),
                "attention_mask": inputs["attention_mask"].astype(np.int64),
            }
            outputs = self.onnx_session.run(None, ort_inputs)
            logits = outputs[0][0]
            probs = np.exp(logits) / np.sum(np.exp(logits))

        # Format result
        label_id = int(np.argmax(probs))
        confidence = float(probs[label_id])

        return {
            "text": text,
            "label": LABEL_NAMES[label_id],
            "label_id": label_id,
            "confidence": confidence,
            "probabilities": {
                LABEL_NAMES[i]: float(probs[i]) for i in range(len(LABEL_NAMES))
            },
        }

    def predict_batch(self, texts: List[str]) -> List[dict]:
        """
        Make batch predictions.

        Args:
            texts: List of input texts

        Returns:
            List of prediction dictionaries
        """
        if not self.is_loaded:
            raise RuntimeError("Model not loaded")

        # Tokenize batch
        inputs = self.tokenizer(
            texts,
            padding="max_length",
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt" if self.model_type == "pytorch" else "np",
        )

        # Inference
        if self.model_type == "pytorch":
            with torch.no_grad():
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                outputs = self.model(**inputs)
                probs = torch.softmax(outputs.logits, dim=-1).cpu().numpy()
        else:
            ort_inputs = {
                "input_ids": inputs["input_ids"].astype(np.int64),
                "attention_mask": inputs["attention_mask"].astype(np.int64),
            }
            outputs = self.onnx_session.run(None, ort_inputs)
            logits = outputs[0]
            probs = np.exp(logits) / np.sum(np.exp(logits), axis=-1, keepdims=True)

        # Format results
        results = []
        for i, text in enumerate(texts):
            label_id = int(np.argmax(probs[i]))
            confidence = float(probs[i][label_id])

            results.append({
                "text": text,
                "label": LABEL_NAMES[label_id],
                "label_id": label_id,
                "confidence": confidence,
                "probabilities": {
                    LABEL_NAMES[j]: float(probs[i][j]) for j in range(len(LABEL_NAMES))
                },
            })

        return results


# Global model service
model_service = ModelService()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager for startup/shutdown."""
    # Startup
    print("Starting up...")
    try:
        model_service.load_model()
    except Exception as e:
        print(f"Warning: Could not load model: {e}")
        print("API will start but predictions will fail until model is available.")

    yield

    # Shutdown
    print("Shutting down...")


# Create FastAPI app
app = FastAPI(
    title="Model Distillation API",
    description="""
    REST API for text classification using a knowledge-distilled student model.
    
    This API serves predictions from a DistilBERT model that was distilled from 
    BERT-base-uncased for SST-2 sentiment classification.
    
    ## Features
    - Single text prediction
    - Batch prediction (up to 64 texts)
    - Health check endpoint
    - Model information endpoint
    
    ## Models
    - **Teacher**: BERT-base-uncased (110M params)
    - **Student**: DistilBERT-base-uncased (66M params)
    
    ## Task
    Binary sentiment classification (positive/negative)
    """,
    version="1.0.0",
    lifespan=lifespan,
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", tags=["Root"])
async def root():
    """Root endpoint with API information."""
    return {
        "name": "Model Distillation API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """Check API health and model status."""
    return HealthResponse(
        status="healthy" if model_service.is_loaded else "degraded",
        model_loaded=model_service.is_loaded,
        model_type=model_service.model_type or "none",
        device=str(model_service.device) if model_service.device else "none",
    )


@app.get("/model/info", response_model=ModelInfoResponse, tags=["Model"])
async def model_info():
    """Get information about the loaded model."""
    if not model_service.is_loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model not loaded",
        )

    return ModelInfoResponse(
        model_name="distilbert-base-uncased (distilled)",
        model_type=model_service.model_type,
        num_labels=len(LABEL_NAMES),
        label_names=LABEL_NAMES,
        max_sequence_length=MAX_LENGTH,
        device=str(model_service.device),
    )


@app.post(
    "/predict",
    response_model=PredictionResponse,
    responses={503: {"model": ErrorResponse}},
    tags=["Prediction"],
)
async def predict(request: PredictionRequest):
    """
    Classify a single text input.
    
    Returns the predicted sentiment label (positive/negative) with confidence score.
    """
    if not model_service.is_loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model not loaded",
        )

    try:
        result = model_service.predict(request.text)
        return PredictionResponse(**result)
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e),
        )


@app.post(
    "/predict/batch",
    response_model=BatchPredictionResponse,
    responses={503: {"model": ErrorResponse}},
    tags=["Prediction"],
)
async def predict_batch(request: BatchPredictionRequest):
    """
    Classify multiple text inputs in a single request.
    
    Accepts up to 64 texts and returns predictions for each.
    """
    if not model_service.is_loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model not loaded",
        )

    try:
        start_time = time.perf_counter()
        results = model_service.predict_batch(request.texts)
        processing_time = (time.perf_counter() - start_time) * 1000

        return BatchPredictionResponse(
            predictions=[PredictionResponse(**r) for r in results],
            processing_time_ms=processing_time,
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e),
        )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
    )

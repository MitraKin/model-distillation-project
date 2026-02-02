"""
Pydantic schemas for the FastAPI application.
"""

from typing import List, Optional
from pydantic import BaseModel, Field


class PredictionRequest(BaseModel):
    """Request schema for text classification prediction."""
    
    text: str = Field(
        ...,
        description="Input text to classify",
        example="This movie was absolutely fantastic!",
        min_length=1,
        max_length=512,
    )


class PredictionResponse(BaseModel):
    """Response schema for text classification prediction."""
    
    text: str = Field(..., description="Input text that was classified")
    label: str = Field(..., description="Predicted label (positive/negative)")
    label_id: int = Field(..., description="Predicted label ID (0 or 1)")
    confidence: float = Field(
        ...,
        description="Confidence score for the prediction",
        ge=0.0,
        le=1.0,
    )
    probabilities: dict = Field(
        ...,
        description="Probability distribution over all classes",
    )


class BatchPredictionRequest(BaseModel):
    """Request schema for batch text classification."""
    
    texts: List[str] = Field(
        ...,
        description="List of texts to classify",
        min_items=1,
        max_items=64,
    )


class BatchPredictionResponse(BaseModel):
    """Response schema for batch text classification."""
    
    predictions: List[PredictionResponse] = Field(
        ...,
        description="List of predictions for each input text",
    )
    processing_time_ms: float = Field(
        ...,
        description="Total processing time in milliseconds",
    )


class HealthResponse(BaseModel):
    """Response schema for health check endpoint."""
    
    status: str = Field(..., description="Service health status")
    model_loaded: bool = Field(..., description="Whether the model is loaded")
    model_type: str = Field(..., description="Type of model (pytorch/onnx)")
    device: str = Field(..., description="Device being used for inference")


class ModelInfoResponse(BaseModel):
    """Response schema for model information endpoint."""
    
    model_name: str = Field(..., description="Name of the model")
    model_type: str = Field(..., description="Type of model (pytorch/onnx)")
    num_labels: int = Field(..., description="Number of output labels")
    label_names: List[str] = Field(..., description="Names of the labels")
    max_sequence_length: int = Field(..., description="Maximum input sequence length")
    device: str = Field(..., description="Device being used")


class ErrorResponse(BaseModel):
    """Response schema for error responses."""
    
    error: str = Field(..., description="Error message")
    detail: Optional[str] = Field(None, description="Detailed error information")

"""
Tests for the Model Distillation Pipeline
"""

import sys
from pathlib import Path

# Add source to path
sys.path.insert(0, str(Path(__file__).parent.parent))


def test_imports():
    """Test that all modules can be imported."""
    from src import data_loader
    from src import teacher_train
    from src import distill_train
    from src import evaluate
    from src import export_onnx
    from src import benchmark
    from app import main
    from app import schemas

    assert data_loader is not None
    assert teacher_train is not None
    assert distill_train is not None
    assert evaluate is not None
    assert export_onnx is not None
    assert benchmark is not None
    assert main is not None
    assert schemas is not None


def test_distillation_loss():
    """Test the distillation loss function."""
    import torch
    from src.distill_train import DistillationLoss

    # Create loss function
    criterion = DistillationLoss(temperature=4.0, alpha=0.5)

    # Create dummy tensors
    batch_size = 4
    num_classes = 2

    student_logits = torch.randn(batch_size, num_classes)
    teacher_logits = torch.randn(batch_size, num_classes)
    labels = torch.randint(0, num_classes, (batch_size,))

    # Compute loss
    loss, components = criterion(student_logits, teacher_logits, labels)

    # Assertions
    assert loss is not None
    assert loss.dim() == 0  # Scalar
    assert loss >= 0  # Loss should be non-negative
    assert "total_loss" in components
    assert "hard_loss" in components
    assert "soft_loss" in components


def test_pydantic_schemas():
    """Test Pydantic schemas."""
    from app.schemas import (
        PredictionRequest,
        PredictionResponse,
        HealthResponse,
    )

    # Test PredictionRequest
    request = PredictionRequest(text="Test text")
    assert request.text == "Test text"

    # Test PredictionResponse
    response = PredictionResponse(
        text="Test",
        label="positive",
        label_id=1,
        confidence=0.95,
        probabilities={"negative": 0.05, "positive": 0.95},
    )
    assert response.label == "positive"
    assert response.confidence == 0.95

    # Test HealthResponse
    health = HealthResponse(
        status="healthy",
        model_loaded=True,
        model_type="pytorch",
        device="cpu",
    )
    assert health.status == "healthy"


def test_data_loader_init():
    """Test data loader initialization."""
    from src.data_loader import SST2DataLoader

    loader = SST2DataLoader(
        tokenizer_name="bert-base-uncased",
        max_length=64,
        batch_size=8,
    )

    assert loader.max_length == 64
    assert loader.batch_size == 8
    assert loader.tokenizer is not None


def test_benchmark_result_dataclass():
    """Test benchmark result dataclass."""
    from src.benchmark import BenchmarkResult
    from dataclasses import asdict

    result = BenchmarkResult(
        model_name="test",
        batch_size=1,
        sequence_length=128,
        num_runs=100,
        mean_latency_ms=5.0,
        std_latency_ms=0.5,
        p50_latency_ms=4.8,
        p95_latency_ms=6.0,
        p99_latency_ms=6.5,
        throughput_samples_per_sec=200.0,
        device="cpu",
    )

    # Convert to dict
    result_dict = asdict(result)

    assert result_dict["model_name"] == "test"
    assert result_dict["mean_latency_ms"] == 5.0


if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])

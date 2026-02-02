# Model Distillation Pipeline - Makefile
# Provides convenient commands for development and deployment

.PHONY: help install train-teacher distill evaluate export benchmark api docker-build docker-up docker-down clean pipeline

# Default target
help:
	@echo "Model Distillation Pipeline - Available Commands"
	@echo "================================================"
	@echo ""
	@echo "Setup:"
	@echo "  make install          Install Python dependencies"
	@echo "  make install-dev      Install with development dependencies"
	@echo ""
	@echo "Training:"
	@echo "  make train-teacher    Train the teacher model (BERT)"
	@echo "  make distill          Run knowledge distillation to train student"
	@echo "  make train-all        Train teacher + distill student"
	@echo ""
	@echo "Evaluation:"
	@echo "  make evaluate         Compare teacher vs student performance"
	@echo "  make benchmark        Run inference benchmarks"
	@echo ""
	@echo "Export:"
	@echo "  make export           Export student to ONNX"
	@echo "  make export-quantized Export with quantization"
	@echo ""
	@echo "API:"
	@echo "  make api              Run FastAPI server locally"
	@echo "  make api-reload       Run with auto-reload (dev)"
	@echo ""
	@echo "Docker:"
	@echo "  make docker-build     Build Docker image"
	@echo "  make docker-up        Start all containers"
	@echo "  make docker-down      Stop all containers"
	@echo "  make docker-logs      View container logs"
	@echo ""
	@echo "Utilities:"
	@echo "  make mlflow           Start MLflow UI"
	@echo "  make clean            Clean generated files"
	@echo "  make lint             Run linters"
	@echo "  make test             Run tests"

# ============================================
# Setup
# ============================================
install:
	pip install -r requirements.txt

install-dev:
	pip install -r requirements.txt
	pip install black isort pytest pytest-cov

# ============================================
# Training
# ============================================
train-teacher:
	python src/teacher_train.py --config configs/train.yaml

distill:
	python src/distill_train.py --config configs/distill.yaml

train-all: train-teacher distill

# ============================================
# Evaluation
# ============================================
evaluate:
	python src/evaluate.py --config configs/eval.yaml

benchmark:
	python src/benchmark.py \
		--teacher-path models/teacher \
		--student-path models/student \
		--onnx-path models/student/student.onnx \
		--output reports/benchmark_results.json

# ============================================
# Export
# ============================================
export:
	python src/export_onnx.py \
		--model-path models/student \
		--output-path models/student/student.onnx \
		--benchmark

export-quantized:
	python src/export_onnx.py \
		--model-path models/student \
		--output-path models/student/student.onnx \
		--quantize

# ============================================
# API
# ============================================
api:
	uvicorn app.main:app --host 0.0.0.0 --port 8000

api-reload:
	uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

# ============================================
# Docker
# ============================================
docker-build:
	docker build -t distillation-api:latest -f docker/Dockerfile .

docker-up:
	docker-compose -f docker/docker-compose.yml up -d

docker-down:
	docker-compose -f docker/docker-compose.yml down

docker-logs:
	docker-compose -f docker/docker-compose.yml logs -f

docker-up-onnx:
	docker-compose -f docker/docker-compose.yml --profile onnx up -d

# ============================================
# MLflow
# ============================================
mlflow:
	mlflow ui --host 0.0.0.0 --port 5000

# ============================================
# Utilities
# ============================================
clean:
	rm -rf __pycache__ */__pycache__ */*/__pycache__
	rm -rf .pytest_cache
	rm -rf mlruns/*
	rm -rf logs/*
	rm -rf reports/*

lint:
	black src/ app/ --check
	isort src/ app/ --check-only

format:
	black src/ app/
	isort src/ app/

test:
	pytest tests/ -v --cov=src --cov=app

# ============================================
# Full Pipeline
# ============================================
pipeline: train-teacher distill evaluate export
	@echo "Full pipeline completed!"
	@echo "Results saved in reports/"
	@echo "Model exported to models/student/student.onnx"

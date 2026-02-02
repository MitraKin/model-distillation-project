# 🎓 Model Distillation Pipeline

<div align="center">

![Python](https://img.shields.io/badge/Python-3.12-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.5+-red.svg)
![Transformers](https://img.shields.io/badge/🤗_Transformers-5.0+-yellow.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-0.128+-green.svg)
![License](https://img.shields.io/badge/License-MIT-lightgrey.svg)

**Production-ready knowledge distillation pipeline for NLP models**

[Overview](#overview) • [Quick Start](#quick-start) • [Results](#results) • [API](#api-deployment) • [Docker](#docker-deployment)

</div>

---

## 📋 Overview

A complete **knowledge distillation pipeline** that compresses BERT (110M params) to DistilBERT (67M params) while maintaining high accuracy on SST-2 sentiment classification.

### What is Knowledge Distillation?

A model compression technique where a smaller "student" model learns from a larger "teacher" model:

```
Loss = α × CE(student, labels) + (1-α) × KL(student/T, teacher/T)
```

- **Hard labels**: Ground truth labels
- **Soft labels**: Teacher's probability distributions (temperature-scaled)

---

## 📁 Project Structure

```
model-distillation-pipeline/
├── configs/                 # YAML configuration files
│   ├── train.yaml          # Teacher training config
│   ├── distill.yaml        # Distillation config
│   └── eval.yaml           # Evaluation config
├── src/                    # Source code
│   ├── teacher_train.py    # Teacher model training
│   ├── distill_train.py    # Knowledge distillation
│   ├── evaluate.py         # Model evaluation
│   ├── export_onnx.py      # ONNX export
│   ├── benchmark.py        # Inference benchmarking
│   └── data_loader.py      # Dataset pipeline
├── app/                    # FastAPI application
│   ├── main.py             # API endpoints
│   └── schemas.py          # Pydantic schemas
├── docker/                 # Docker files
│   ├── Dockerfile
│   └── docker-compose.yml
├── models/                 # Saved models
│   ├── teacher/            # BERT checkpoints
│   └── student/            # DistilBERT checkpoints
├── notebooks/              # Jupyter notebooks
│   └── EDA.ipynb           # Data exploration
├── reports/                # Evaluation reports
├── mlruns/                 # MLflow tracking
├── requirements.txt
├── Makefile
└── README.md
```

---

## 🚀 Quick Start

### Prerequisites

- Python 3.10+ (3.12 recommended)
- NVIDIA GPU with CUDA (optional, for faster training)
- 8GB+ RAM

### Installation

```bash
# Clone repository
git clone https://github.com/yourusername/model-distillation-pipeline.git
cd model-distillation-pipeline

# Create virtual environment (Python 3.12 for CUDA support)
python -m venv .venv
.venv\Scripts\activate  # Windows
# source .venv/bin/activate  # Linux/Mac

# Install dependencies
pip install -r requirements.txt

# For GPU support (CUDA 12.1)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

### Run Pipeline

**Using Python directly (Windows):**

```bash
# 1. Train teacher model (BERT)
python src/teacher_train.py --config configs/train.yaml

# 2. Distill to student (DistilBERT)
python src/distill_train.py --config configs/distill.yaml

# 3. Evaluate both models
python src/evaluate.py --config configs/eval.yaml

# 4. Export to ONNX (optional)
python src/export_onnx.py --model-path models/student

# 5. Start API server
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

**Using Make (Linux/Mac):**

```bash
make train-teacher   # Train BERT teacher
make distill         # Distill to DistilBERT
make evaluate        # Compare models
make export          # Export to ONNX
make api             # Start API server
make pipeline        # Run full pipeline
```

---

## 📊 Results

### Model Comparison

| Metric | Teacher (BERT) | Student (DistilBERT) | Change |
|--------|----------------|----------------------|--------|
| **Parameters** | 109.5M | 67.0M | **-39%** |
| **Model Size** | 418 MB | 255 MB | **-39%** |
| **Accuracy** | 92.55% | 91.40% | -1.2% |
| **F1 Score** | 0.925 | 0.914 | -1.2% |
| **Latency** | 721 ms | 355 ms | **2x faster** |
| **Throughput** | 89 samples/s | 180 samples/s | **2x higher** |

### Key Achievements

- ✅ **98.8% Accuracy Retention** - Student maintains 91.4% vs teacher's 92.5%
- ✅ **39% Size Reduction** - From 418MB to 255MB
- ✅ **2x Faster Inference** - 355ms vs 721ms per batch
- ✅ **2x Higher Throughput** - 180 vs 89 samples/second

### Hyperparameters

| Parameter | Value | Description |
|-----------|-------|-------------|
| Temperature | 4.0 | Softens probability distribution |
| Alpha | 0.5 | Balance between hard/soft labels |
| Learning Rate | 5e-5 | Student learning rate |
| Batch Size | 16 | Training batch size |
| Epochs | 3 | Distillation epochs |

---

## 🌐 API Deployment

### Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | API information |
| GET | `/health` | Health check |
| GET | `/model/info` | Model information |
| POST | `/predict` | Single prediction |
| POST | `/predict/batch` | Batch prediction |

### Example

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{"text": "This movie was fantastic!"}'
```

```json
{
  "text": "This movie was fantastic!",
  "label": "positive",
  "confidence": 0.98,
  "probabilities": {"negative": 0.02, "positive": 0.98}
}
```

Interactive docs: `http://localhost:8000/docs`

---

## 🐳 Docker Deployment

```bash
# Build and run
docker build -t distillation-api:latest -f docker/Dockerfile .
docker run -p 8000:8000 distillation-api:latest

# Or use docker-compose (includes MLflow)
docker-compose -f docker/docker-compose.yml up -d
```

Services:
- **API** - `localhost:8000` - FastAPI inference
- **MLflow** - `localhost:5000` - Experiment tracking

---

## 📈 MLflow Tracking

```bash
mlflow ui --host 0.0.0.0 --port 5000
```

View training metrics, model artifacts, and experiment comparisons at `http://localhost:5000`.

---

## 🛠 Development

```bash
# Format code
black src/ app/
isort src/ app/

# Run tests
pytest tests/ -v

# Run linters
black src/ app/ --check
isort src/ app/ --check-only
```

---

## 📚 References

- [Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531) - Hinton et al.
- [DistilBERT](https://arxiv.org/abs/1910.01108) - Sanh et al.
- [HuggingFace Transformers](https://huggingface.co/transformers/)
- [SST-2 Dataset](https://nlp.stanford.edu/sentiment/)

---

## 📄 License

MIT License - see [LICENSE](LICENSE) for details.

---

<div align="center">

**Built with ❤️ using PyTorch & HuggingFace**

</div>

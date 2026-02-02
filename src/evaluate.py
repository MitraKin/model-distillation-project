"""
Evaluation Module
Compares teacher and student models on accuracy, F1, latency, and throughput.
"""

import os
import sys
import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import yaml
import mlflow
import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
    classification_report,
)
from transformers import AutoModelForSequenceClassification, AutoTokenizer
import matplotlib.pyplot as plt
import seaborn as sns

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))
from src.data_loader import SST2DataLoader


class ModelEvaluator:
    """Evaluator for comparing teacher and student models."""

    def __init__(self, config: Dict):
        """
        Initialize the evaluator.

        Args:
            config: Evaluation configuration dictionary
        """
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")

        # Models
        self.teacher_model = None
        self.student_model = None
        self.teacher_tokenizer = None
        self.student_tokenizer = None

        # Data
        self.val_loader = None

        # Results
        self.results = {}

    def load_models(self):
        """Load teacher and student models."""
        # Load teacher
        teacher_path = self.config["teacher"]["model_path"]
        print(f"Loading teacher model from: {teacher_path}")
        self.teacher_model = AutoModelForSequenceClassification.from_pretrained(teacher_path)
        self.teacher_tokenizer = AutoTokenizer.from_pretrained(teacher_path)
        self.teacher_model.to(self.device)
        self.teacher_model.eval()

        # Load student
        student_path = self.config["student"]["model_path"]
        print(f"Loading student model from: {student_path}")
        self.student_model = AutoModelForSequenceClassification.from_pretrained(student_path)
        self.student_tokenizer = AutoTokenizer.from_pretrained(student_path)
        self.student_model.to(self.device)
        self.student_model.eval()

    def load_data(self):
        """Load validation data."""
        data_module = SST2DataLoader(
            tokenizer_name=self.config["student"]["model_path"],
            max_length=self.config["data"]["max_length"],
            batch_size=self.config["evaluation"]["batch_size"],
        )
        data_module.prepare_dataset()
        _, self.val_loader = data_module.get_dataloaders()
        print(f"Validation batches: {len(self.val_loader)}")

    def get_model_size(self, model: torch.nn.Module) -> Dict:
        """
        Get model size information.

        Args:
            model: PyTorch model

        Returns:
            Dictionary with size metrics
        """
        # Count parameters
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

        # Estimate model size in memory
        param_size = sum(p.numel() * p.element_size() for p in model.parameters())
        buffer_size = sum(b.numel() * b.element_size() for b in model.buffers())
        total_size_mb = (param_size + buffer_size) / (1024 * 1024)

        return {
            "total_params": total_params,
            "trainable_params": trainable_params,
            "size_mb": total_size_mb,
        }

    @torch.no_grad()
    def evaluate_accuracy(self, model: torch.nn.Module) -> Dict:
        """
        Evaluate model accuracy and classification metrics.

        Args:
            model: Model to evaluate

        Returns:
            Dictionary with accuracy metrics
        """
        model.eval()
        all_predictions = []
        all_labels = []
        all_probs = []

        for batch in tqdm(self.val_loader, desc="Evaluating accuracy"):
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)
            labels = batch["label"].to(self.device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            probs = torch.softmax(outputs.logits, dim=-1)
            predictions = torch.argmax(outputs.logits, dim=-1)

            all_predictions.extend(predictions.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

        return {
            "accuracy": accuracy_score(all_labels, all_predictions),
            "f1": f1_score(all_labels, all_predictions, average="weighted"),
            "precision": precision_score(all_labels, all_predictions, average="weighted"),
            "recall": recall_score(all_labels, all_predictions, average="weighted"),
            "confusion_matrix": confusion_matrix(all_labels, all_predictions).tolist(),
            "predictions": all_predictions,
            "labels": all_labels,
            "probabilities": all_probs,
        }

    @torch.no_grad()
    def benchmark_latency(
        self,
        model: torch.nn.Module,
        num_warmup: int = 10,
        num_runs: int = 100,
    ) -> Dict:
        """
        Benchmark model inference latency.

        Args:
            model: Model to benchmark
            num_warmup: Number of warmup runs
            num_runs: Number of benchmark runs

        Returns:
            Dictionary with latency metrics
        """
        model.eval()

        # Get a sample batch
        sample_batch = next(iter(self.val_loader))
        input_ids = sample_batch["input_ids"].to(self.device)
        attention_mask = sample_batch["attention_mask"].to(self.device)

        # Warmup
        print("Warming up...")
        for _ in range(num_warmup):
            _ = model(input_ids=input_ids, attention_mask=attention_mask)

        # Synchronize GPU
        if self.device.type == "cuda":
            torch.cuda.synchronize()

        # Benchmark
        latencies = []
        print(f"Running {num_runs} benchmark iterations...")
        for _ in tqdm(range(num_runs), desc="Benchmarking"):
            start_time = time.perf_counter()
            _ = model(input_ids=input_ids, attention_mask=attention_mask)

            if self.device.type == "cuda":
                torch.cuda.synchronize()

            end_time = time.perf_counter()
            latencies.append((end_time - start_time) * 1000)  # Convert to ms

        latencies = np.array(latencies)
        batch_size = input_ids.shape[0]

        return {
            "mean_latency_ms": float(np.mean(latencies)),
            "std_latency_ms": float(np.std(latencies)),
            "p50_latency_ms": float(np.percentile(latencies, 50)),
            "p95_latency_ms": float(np.percentile(latencies, 95)),
            "p99_latency_ms": float(np.percentile(latencies, 99)),
            "throughput_samples_per_sec": batch_size / (np.mean(latencies) / 1000),
            "batch_size": batch_size,
        }

    def run_full_evaluation(self) -> Dict:
        """
        Run complete evaluation comparing teacher and student.

        Returns:
            Dictionary with all evaluation results
        """
        print("\n" + "=" * 60)
        print("EVALUATING TEACHER MODEL")
        print("=" * 60)

        # Teacher evaluation
        teacher_size = self.get_model_size(self.teacher_model)
        teacher_accuracy = self.evaluate_accuracy(self.teacher_model)
        teacher_latency = self.benchmark_latency(
            self.teacher_model,
            num_warmup=self.config["evaluation"]["num_warmup_runs"],
            num_runs=self.config["evaluation"]["num_benchmark_runs"],
        )

        print("\n" + "=" * 60)
        print("EVALUATING STUDENT MODEL")
        print("=" * 60)

        # Student evaluation
        student_size = self.get_model_size(self.student_model)
        student_accuracy = self.evaluate_accuracy(self.student_model)
        student_latency = self.benchmark_latency(
            self.student_model,
            num_warmup=self.config["evaluation"]["num_warmup_runs"],
            num_runs=self.config["evaluation"]["num_benchmark_runs"],
        )

        # Compile results
        self.results = {
            "teacher": {
                "size": teacher_size,
                "accuracy": {
                    k: v for k, v in teacher_accuracy.items()
                    if k not in ["predictions", "labels", "probabilities"]
                },
                "latency": teacher_latency,
            },
            "student": {
                "size": student_size,
                "accuracy": {
                    k: v for k, v in student_accuracy.items()
                    if k not in ["predictions", "labels", "probabilities"]
                },
                "latency": student_latency,
            },
            "comparison": {
                "accuracy_retention": student_accuracy["accuracy"] / teacher_accuracy["accuracy"] * 100,
                "f1_retention": student_accuracy["f1"] / teacher_accuracy["f1"] * 100,
                "size_reduction": (1 - student_size["size_mb"] / teacher_size["size_mb"]) * 100,
                "param_reduction": (1 - student_size["total_params"] / teacher_size["total_params"]) * 100,
                "speedup": teacher_latency["mean_latency_ms"] / student_latency["mean_latency_ms"],
            },
        }

        return self.results

    def print_results(self):
        """Print formatted evaluation results."""
        print("\n" + "=" * 80)
        print("EVALUATION RESULTS")
        print("=" * 80)

        # Create comparison table
        comparison_data = {
            "Metric": [
                "Parameters",
                "Model Size (MB)",
                "Accuracy",
                "F1 Score",
                "Precision",
                "Recall",
                "Mean Latency (ms)",
                "P95 Latency (ms)",
                "Throughput (samples/sec)",
            ],
            "Teacher": [
                f"{self.results['teacher']['size']['total_params']:,}",
                f"{self.results['teacher']['size']['size_mb']:.2f}",
                f"{self.results['teacher']['accuracy']['accuracy']:.4f}",
                f"{self.results['teacher']['accuracy']['f1']:.4f}",
                f"{self.results['teacher']['accuracy']['precision']:.4f}",
                f"{self.results['teacher']['accuracy']['recall']:.4f}",
                f"{self.results['teacher']['latency']['mean_latency_ms']:.2f}",
                f"{self.results['teacher']['latency']['p95_latency_ms']:.2f}",
                f"{self.results['teacher']['latency']['throughput_samples_per_sec']:.1f}",
            ],
            "Student": [
                f"{self.results['student']['size']['total_params']:,}",
                f"{self.results['student']['size']['size_mb']:.2f}",
                f"{self.results['student']['accuracy']['accuracy']:.4f}",
                f"{self.results['student']['accuracy']['f1']:.4f}",
                f"{self.results['student']['accuracy']['precision']:.4f}",
                f"{self.results['student']['accuracy']['recall']:.4f}",
                f"{self.results['student']['latency']['mean_latency_ms']:.2f}",
                f"{self.results['student']['latency']['p95_latency_ms']:.2f}",
                f"{self.results['student']['latency']['throughput_samples_per_sec']:.1f}",
            ],
        }

        df = pd.DataFrame(comparison_data)
        print("\n" + df.to_string(index=False))

        # Print comparison summary
        print("\n" + "-" * 80)
        print("DISTILLATION SUMMARY")
        print("-" * 80)
        print(f"Accuracy Retention: {self.results['comparison']['accuracy_retention']:.2f}%")
        print(f"F1 Retention: {self.results['comparison']['f1_retention']:.2f}%")
        print(f"Size Reduction: {self.results['comparison']['size_reduction']:.2f}%")
        print(f"Parameter Reduction: {self.results['comparison']['param_reduction']:.2f}%")
        print(f"Speedup: {self.results['comparison']['speedup']:.2f}x")

    def save_results(self, output_dir: str):
        """
        Save results to files.

        Args:
            output_dir: Directory to save results
        """
        os.makedirs(output_dir, exist_ok=True)

        # Save JSON results
        results_path = os.path.join(output_dir, "evaluation_results.json")
        with open(results_path, "w") as f:
            json.dump(self.results, f, indent=2)
        print(f"\nResults saved to {results_path}")

        # Create comparison plots
        self._create_plots(output_dir)

    def _create_plots(self, output_dir: str):
        """Create comparison plots."""
        # Set style
        plt.style.use("seaborn-v0_8-whitegrid")
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        # 1. Accuracy comparison bar chart
        ax1 = axes[0, 0]
        metrics = ["Accuracy", "F1", "Precision", "Recall"]
        teacher_vals = [
            self.results["teacher"]["accuracy"]["accuracy"],
            self.results["teacher"]["accuracy"]["f1"],
            self.results["teacher"]["accuracy"]["precision"],
            self.results["teacher"]["accuracy"]["recall"],
        ]
        student_vals = [
            self.results["student"]["accuracy"]["accuracy"],
            self.results["student"]["accuracy"]["f1"],
            self.results["student"]["accuracy"]["precision"],
            self.results["student"]["accuracy"]["recall"],
        ]

        x = np.arange(len(metrics))
        width = 0.35
        ax1.bar(x - width/2, teacher_vals, width, label="Teacher (BERT)", color="#2196F3")
        ax1.bar(x + width/2, student_vals, width, label="Student (DistilBERT)", color="#4CAF50")
        ax1.set_ylabel("Score")
        ax1.set_title("Classification Metrics Comparison")
        ax1.set_xticks(x)
        ax1.set_xticklabels(metrics)
        ax1.legend()
        ax1.set_ylim([0.8, 1.0])

        # 2. Model size comparison
        ax2 = axes[0, 1]
        sizes = [
            self.results["teacher"]["size"]["size_mb"],
            self.results["student"]["size"]["size_mb"],
        ]
        colors = ["#2196F3", "#4CAF50"]
        bars = ax2.bar(["Teacher\n(BERT)", "Student\n(DistilBERT)"], sizes, color=colors)
        ax2.set_ylabel("Size (MB)")
        ax2.set_title("Model Size Comparison")
        for bar, size in zip(bars, sizes):
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
                    f"{size:.1f} MB", ha="center", va="bottom", fontweight="bold")

        # 3. Latency comparison
        ax3 = axes[1, 0]
        latencies = [
            self.results["teacher"]["latency"]["mean_latency_ms"],
            self.results["student"]["latency"]["mean_latency_ms"],
        ]
        bars = ax3.bar(["Teacher\n(BERT)", "Student\n(DistilBERT)"], latencies, color=colors)
        ax3.set_ylabel("Latency (ms)")
        ax3.set_title("Inference Latency Comparison")
        for bar, lat in zip(bars, latencies):
            ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                    f"{lat:.2f} ms", ha="center", va="bottom", fontweight="bold")

        # 4. Throughput comparison
        ax4 = axes[1, 1]
        throughputs = [
            self.results["teacher"]["latency"]["throughput_samples_per_sec"],
            self.results["student"]["latency"]["throughput_samples_per_sec"],
        ]
        bars = ax4.bar(["Teacher\n(BERT)", "Student\n(DistilBERT)"], throughputs, color=colors)
        ax4.set_ylabel("Samples/sec")
        ax4.set_title("Throughput Comparison")
        for bar, tp in zip(bars, throughputs):
            ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 10,
                    f"{tp:.1f}", ha="center", va="bottom", fontweight="bold")

        plt.tight_layout()
        plot_path = os.path.join(output_dir, "comparison_plots.png")
        plt.savefig(plot_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"Plots saved to {plot_path}")

    def log_to_mlflow(self):
        """Log results to MLflow."""
        mlflow.set_tracking_uri(self.config["mlflow"]["tracking_uri"])
        mlflow.set_experiment(self.config["mlflow"]["experiment_name"])

        with mlflow.start_run(run_name="model-evaluation"):
            # Log teacher metrics
            mlflow.log_metrics({
                "teacher_accuracy": self.results["teacher"]["accuracy"]["accuracy"],
                "teacher_f1": self.results["teacher"]["accuracy"]["f1"],
                "teacher_latency_ms": self.results["teacher"]["latency"]["mean_latency_ms"],
                "teacher_size_mb": self.results["teacher"]["size"]["size_mb"],
            })

            # Log student metrics
            mlflow.log_metrics({
                "student_accuracy": self.results["student"]["accuracy"]["accuracy"],
                "student_f1": self.results["student"]["accuracy"]["f1"],
                "student_latency_ms": self.results["student"]["latency"]["mean_latency_ms"],
                "student_size_mb": self.results["student"]["size"]["size_mb"],
            })

            # Log comparison metrics
            mlflow.log_metrics({
                "accuracy_retention": self.results["comparison"]["accuracy_retention"],
                "f1_retention": self.results["comparison"]["f1_retention"],
                "size_reduction_pct": self.results["comparison"]["size_reduction"],
                "speedup": self.results["comparison"]["speedup"],
            })

            # Log artifacts
            output_dir = self.config["output"]["report_dir"]
            if os.path.exists(output_dir):
                mlflow.log_artifacts(output_dir)


def load_config(config_path: str) -> Dict:
    """Load configuration from YAML file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser(description="Evaluate Teacher vs Student Models")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/eval.yaml",
        help="Path to evaluation configuration",
    )
    args = parser.parse_args()

    # Load config
    config = load_config(args.config)
    print(f"Loaded config from {args.config}")

    # Run evaluation
    evaluator = ModelEvaluator(config)
    evaluator.load_models()
    evaluator.load_data()
    evaluator.run_full_evaluation()
    evaluator.print_results()
    evaluator.save_results(config["output"]["report_dir"])
    evaluator.log_to_mlflow()


if __name__ == "__main__":
    main()

"""
Benchmark Module
Comprehensive benchmarking for model inference performance.
"""

import os
import sys
import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, asdict

import torch
import yaml
import numpy as np
import pandas as pd
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# Try ONNX Runtime
try:
    import onnxruntime as ort
    ONNX_AVAILABLE = True
except ImportError:
    ONNX_AVAILABLE = False


@dataclass
class BenchmarkResult:
    """Container for benchmark results."""
    model_name: str
    batch_size: int
    sequence_length: int
    num_runs: int
    mean_latency_ms: float
    std_latency_ms: float
    p50_latency_ms: float
    p95_latency_ms: float
    p99_latency_ms: float
    throughput_samples_per_sec: float
    memory_mb: Optional[float] = None
    device: str = "cpu"


class ModelBenchmarker:
    """Benchmark inference performance for different model formats."""

    def __init__(self, max_length: int = 128):
        """
        Initialize the benchmarker.

        Args:
            max_length: Maximum sequence length
        """
        self.max_length = max_length
        self.results: List[BenchmarkResult] = []

    def benchmark_pytorch(
        self,
        model_path: str,
        model_name: str = "pytorch",
        batch_sizes: List[int] = [1, 8, 16, 32],
        num_warmup: int = 10,
        num_runs: int = 100,
        device: str = "cuda",
    ) -> List[BenchmarkResult]:
        """
        Benchmark PyTorch model inference.

        Args:
            model_path: Path to the model
            model_name: Name for results
            batch_sizes: List of batch sizes to test
            num_warmup: Number of warmup runs
            num_runs: Number of benchmark runs
            device: Device to run on

        Returns:
            List of benchmark results
        """
        print(f"\n{'=' * 60}")
        print(f"Benchmarking PyTorch Model: {model_name}")
        print(f"Device: {device}")
        print('=' * 60)

        # Load model
        device = torch.device(device if torch.cuda.is_available() and device == "cuda" else "cpu")
        model = AutoModelForSequenceClassification.from_pretrained(model_path)
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        model.to(device)
        model.eval()

        results = []

        for batch_size in batch_sizes:
            print(f"\nBatch size: {batch_size}")

            # Create dummy inputs
            dummy_texts = ["This is a sample text for benchmarking."] * batch_size
            inputs = tokenizer(
                dummy_texts,
                padding="max_length",
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            inputs = {k: v.to(device) for k, v in inputs.items()}

            # Warmup
            with torch.no_grad():
                for _ in range(num_warmup):
                    _ = model(**inputs)

            if device.type == "cuda":
                torch.cuda.synchronize()

            # Benchmark
            latencies = []
            with torch.no_grad():
                for _ in tqdm(range(num_runs), desc="Benchmarking"):
                    start = time.perf_counter()
                    _ = model(**inputs)
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    end = time.perf_counter()
                    latencies.append((end - start) * 1000)

            latencies = np.array(latencies)

            # Get memory usage
            memory_mb = None
            if device.type == "cuda":
                memory_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)

            result = BenchmarkResult(
                model_name=model_name,
                batch_size=batch_size,
                sequence_length=self.max_length,
                num_runs=num_runs,
                mean_latency_ms=float(np.mean(latencies)),
                std_latency_ms=float(np.std(latencies)),
                p50_latency_ms=float(np.percentile(latencies, 50)),
                p95_latency_ms=float(np.percentile(latencies, 95)),
                p99_latency_ms=float(np.percentile(latencies, 99)),
                throughput_samples_per_sec=batch_size / (np.mean(latencies) / 1000),
                memory_mb=memory_mb,
                device=str(device),
            )

            results.append(result)
            self.results.append(result)

            print(f"  Mean latency: {result.mean_latency_ms:.2f} ms")
            print(f"  Throughput: {result.throughput_samples_per_sec:.1f} samples/sec")

        return results

    def benchmark_onnx(
        self,
        onnx_path: str,
        tokenizer_path: str,
        model_name: str = "onnx",
        batch_sizes: List[int] = [1, 8, 16, 32],
        num_warmup: int = 10,
        num_runs: int = 100,
        use_gpu: bool = False,
    ) -> List[BenchmarkResult]:
        """
        Benchmark ONNX model inference.

        Args:
            onnx_path: Path to ONNX model
            tokenizer_path: Path to tokenizer
            model_name: Name for results
            batch_sizes: List of batch sizes to test
            num_warmup: Number of warmup runs
            num_runs: Number of benchmark runs
            use_gpu: Whether to use GPU (if available)

        Returns:
            List of benchmark results
        """
        if not ONNX_AVAILABLE:
            print("ONNX Runtime not available, skipping ONNX benchmark")
            return []

        print(f"\n{'=' * 60}")
        print(f"Benchmarking ONNX Model: {model_name}")
        print('=' * 60)

        # Setup providers
        if use_gpu and "CUDAExecutionProvider" in ort.get_available_providers():
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            device = "cuda"
        else:
            providers = ["CPUExecutionProvider"]
            device = "cpu"

        print(f"Providers: {providers}")

        # Create session
        session = ort.InferenceSession(onnx_path, providers=providers)
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)

        results = []

        for batch_size in batch_sizes:
            print(f"\nBatch size: {batch_size}")

            # Create dummy inputs
            dummy_texts = ["This is a sample text for benchmarking."] * batch_size
            inputs = tokenizer(
                dummy_texts,
                padding="max_length",
                truncation=True,
                max_length=self.max_length,
                return_tensors="np",
            )

            ort_inputs = {
                "input_ids": inputs["input_ids"].astype(np.int64),
                "attention_mask": inputs["attention_mask"].astype(np.int64),
            }

            # Warmup
            for _ in range(num_warmup):
                _ = session.run(None, ort_inputs)

            # Benchmark
            latencies = []
            for _ in tqdm(range(num_runs), desc="Benchmarking"):
                start = time.perf_counter()
                _ = session.run(None, ort_inputs)
                end = time.perf_counter()
                latencies.append((end - start) * 1000)

            latencies = np.array(latencies)

            result = BenchmarkResult(
                model_name=model_name,
                batch_size=batch_size,
                sequence_length=self.max_length,
                num_runs=num_runs,
                mean_latency_ms=float(np.mean(latencies)),
                std_latency_ms=float(np.std(latencies)),
                p50_latency_ms=float(np.percentile(latencies, 50)),
                p95_latency_ms=float(np.percentile(latencies, 95)),
                p99_latency_ms=float(np.percentile(latencies, 99)),
                throughput_samples_per_sec=batch_size / (np.mean(latencies) / 1000),
                device=device,
            )

            results.append(result)
            self.results.append(result)

            print(f"  Mean latency: {result.mean_latency_ms:.2f} ms")
            print(f"  Throughput: {result.throughput_samples_per_sec:.1f} samples/sec")

        return results

    def print_summary(self):
        """Print summary of all benchmark results."""
        if not self.results:
            print("No benchmark results available.")
            return

        print("\n" + "=" * 80)
        print("BENCHMARK SUMMARY")
        print("=" * 80)

        # Convert to DataFrame
        df = pd.DataFrame([asdict(r) for r in self.results])

        # Group by model and batch size
        summary = df.pivot_table(
            index=["model_name", "device"],
            columns="batch_size",
            values=["mean_latency_ms", "throughput_samples_per_sec"],
            aggfunc="first",
        )

        print("\nLatency (ms) by Batch Size:")
        print(summary["mean_latency_ms"].to_string())

        print("\nThroughput (samples/sec) by Batch Size:")
        print(summary["throughput_samples_per_sec"].to_string())

    def save_results(self, output_path: str):
        """
        Save benchmark results to JSON.

        Args:
            output_path: Path to save results
        """
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        results_dict = {
            "benchmarks": [asdict(r) for r in self.results],
            "metadata": {
                "max_length": self.max_length,
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            },
        }

        with open(output_path, "w") as f:
            json.dump(results_dict, f, indent=2)

        print(f"\nResults saved to: {output_path}")


def run_full_benchmark(
    teacher_path: str = "models/teacher",
    student_path: str = "models/student",
    onnx_path: str = "models/student/student.onnx",
    output_path: str = "reports/benchmark_results.json",
    max_length: int = 128,
):
    """
    Run complete benchmark comparing all model variants.

    Args:
        teacher_path: Path to teacher model
        student_path: Path to student model
        onnx_path: Path to ONNX model
        output_path: Path for results
        max_length: Maximum sequence length
    """
    benchmarker = ModelBenchmarker(max_length=max_length)

    # Determine device
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Benchmark teacher (PyTorch)
    if os.path.exists(teacher_path):
        benchmarker.benchmark_pytorch(
            teacher_path,
            model_name="teacher_pytorch",
            batch_sizes=[1, 8, 16, 32],
            device=device,
        )

    # Benchmark student (PyTorch)
    if os.path.exists(student_path):
        benchmarker.benchmark_pytorch(
            student_path,
            model_name="student_pytorch",
            batch_sizes=[1, 8, 16, 32],
            device=device,
        )

    # Benchmark ONNX
    if ONNX_AVAILABLE and os.path.exists(onnx_path):
        benchmarker.benchmark_onnx(
            onnx_path,
            student_path,
            model_name="student_onnx",
            batch_sizes=[1, 8, 16, 32],
            use_gpu=(device == "cuda"),
        )

    # Print and save results
    benchmarker.print_summary()
    benchmarker.save_results(output_path)


def main():
    parser = argparse.ArgumentParser(description="Benchmark Model Inference")
    parser.add_argument(
        "--teacher-path",
        type=str,
        default="models/teacher",
        help="Path to teacher model",
    )
    parser.add_argument(
        "--student-path",
        type=str,
        default="models/student",
        help="Path to student model",
    )
    parser.add_argument(
        "--onnx-path",
        type=str,
        default="models/student/student.onnx",
        help="Path to ONNX model",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="reports/benchmark_results.json",
        help="Path for benchmark results",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=128,
        help="Maximum sequence length",
    )
    args = parser.parse_args()

    run_full_benchmark(
        teacher_path=args.teacher_path,
        student_path=args.student_path,
        onnx_path=args.onnx_path,
        output_path=args.output,
        max_length=args.max_length,
    )


if __name__ == "__main__":
    main()

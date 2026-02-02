"""
ONNX Export Module
Exports the student model to ONNX format for production deployment.
"""

import os
import sys
import argparse
from pathlib import Path
from typing import Dict, Optional

import torch
import yaml
import numpy as np
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# Try to import ONNX-related packages
try:
    import onnx
    import onnxruntime as ort
    ONNX_AVAILABLE = True
except ImportError:
    ONNX_AVAILABLE = False
    print("Warning: onnx or onnxruntime not installed. Install with: pip install onnx onnxruntime")


class ONNXExporter:
    """Export PyTorch models to ONNX format."""

    def __init__(
        self,
        model_path: str,
        output_path: str = "models/student/student.onnx",
        max_length: int = 128,
        opset_version: int = 14,
    ):
        """
        Initialize the ONNX exporter.

        Args:
            model_path: Path to the PyTorch model
            output_path: Path to save the ONNX model
            max_length: Maximum sequence length
            opset_version: ONNX opset version
        """
        self.model_path = model_path
        self.output_path = output_path
        self.max_length = max_length
        self.opset_version = opset_version
        self.device = torch.device("cpu")  # Export on CPU for compatibility

        self.model = None
        self.tokenizer = None

    def load_model(self):
        """Load the PyTorch model and tokenizer."""
        print(f"Loading model from: {self.model_path}")
        self.model = AutoModelForSequenceClassification.from_pretrained(self.model_path)
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
        self.model.to(self.device)
        self.model.eval()

        # Print model info
        total_params = sum(p.numel() for p in self.model.parameters())
        print(f"Model parameters: {total_params:,}")

    def export_onnx(self) -> str:
        """
        Export the model to ONNX format.

        Returns:
            Path to the exported ONNX model
        """
        if not ONNX_AVAILABLE:
            raise ImportError("onnx and onnxruntime are required for export")

        if self.model is None:
            self.load_model()

        # Create output directory
        os.makedirs(os.path.dirname(self.output_path), exist_ok=True)

        # Create dummy inputs
        dummy_text = "This is a sample text for ONNX export."
        dummy_inputs = self.tokenizer(
            dummy_text,
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )

        input_ids = dummy_inputs["input_ids"].to(self.device)
        attention_mask = dummy_inputs["attention_mask"].to(self.device)

        # Define input/output names
        input_names = ["input_ids", "attention_mask"]
        output_names = ["logits"]

        # Define dynamic axes for variable batch size and sequence length
        dynamic_axes = {
            "input_ids": {0: "batch_size", 1: "sequence"},
            "attention_mask": {0: "batch_size", 1: "sequence"},
            "logits": {0: "batch_size"},
        }

        print(f"Exporting model to ONNX...")
        print(f"  Opset version: {self.opset_version}")
        print(f"  Max sequence length: {self.max_length}")

        # Export to ONNX
        torch.onnx.export(
            self.model,
            (input_ids, attention_mask),
            self.output_path,
            input_names=input_names,
            output_names=output_names,
            dynamic_axes=dynamic_axes,
            opset_version=self.opset_version,
            do_constant_folding=True,
            export_params=True,
        )

        print(f"Model exported to: {self.output_path}")

        # Get file size
        file_size_mb = os.path.getsize(self.output_path) / (1024 * 1024)
        print(f"ONNX model size: {file_size_mb:.2f} MB")

        return self.output_path

    def validate_onnx(self) -> bool:
        """
        Validate the exported ONNX model.

        Returns:
            True if validation passes
        """
        if not ONNX_AVAILABLE:
            raise ImportError("onnx is required for validation")

        print("\nValidating ONNX model...")

        # Load and check ONNX model
        onnx_model = onnx.load(self.output_path)
        onnx.checker.check_model(onnx_model)
        print("✓ ONNX model structure is valid")

        # Test inference with ONNX Runtime
        print("Testing inference with ONNX Runtime...")
        session = ort.InferenceSession(
            self.output_path,
            providers=["CPUExecutionProvider"],
        )

        # Create test input
        test_text = "This movie was absolutely fantastic!"
        test_inputs = self.tokenizer(
            test_text,
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="np",
        )

        # Run inference
        ort_inputs = {
            "input_ids": test_inputs["input_ids"].astype(np.int64),
            "attention_mask": test_inputs["attention_mask"].astype(np.int64),
        }
        ort_outputs = session.run(None, ort_inputs)

        # Compare with PyTorch
        with torch.no_grad():
            pt_inputs = self.tokenizer(
                test_text,
                padding="max_length",
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            pt_outputs = self.model(**pt_inputs)
            pt_logits = pt_outputs.logits.numpy()

        # Check numerical similarity
        np.testing.assert_allclose(ort_outputs[0], pt_logits, rtol=1e-3, atol=1e-5)
        print("✓ ONNX Runtime outputs match PyTorch outputs")

        # Print test prediction
        predicted_class = np.argmax(ort_outputs[0], axis=-1)[0]
        label_names = ["negative", "positive"]
        print(f"\nTest prediction:")
        print(f"  Text: '{test_text}'")
        print(f"  Predicted: {label_names[predicted_class]} (class {predicted_class})")
        print(f"  Logits: {ort_outputs[0][0]}")

        return True

    def benchmark_onnx(self, num_runs: int = 100) -> Dict:
        """
        Benchmark ONNX model inference.

        Args:
            num_runs: Number of benchmark runs

        Returns:
            Dictionary with benchmark results
        """
        import time

        print(f"\nBenchmarking ONNX inference ({num_runs} runs)...")

        # Create session
        session = ort.InferenceSession(
            self.output_path,
            providers=["CPUExecutionProvider"],
        )

        # Create test input
        test_text = "This is a test sentence for benchmarking."
        test_inputs = self.tokenizer(
            test_text,
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="np",
        )

        ort_inputs = {
            "input_ids": test_inputs["input_ids"].astype(np.int64),
            "attention_mask": test_inputs["attention_mask"].astype(np.int64),
        }

        # Warmup
        for _ in range(10):
            _ = session.run(None, ort_inputs)

        # Benchmark
        latencies = []
        for _ in range(num_runs):
            start = time.perf_counter()
            _ = session.run(None, ort_inputs)
            end = time.perf_counter()
            latencies.append((end - start) * 1000)

        latencies = np.array(latencies)

        results = {
            "mean_latency_ms": float(np.mean(latencies)),
            "std_latency_ms": float(np.std(latencies)),
            "p50_latency_ms": float(np.percentile(latencies, 50)),
            "p95_latency_ms": float(np.percentile(latencies, 95)),
            "p99_latency_ms": float(np.percentile(latencies, 99)),
            "throughput_samples_per_sec": 1000 / np.mean(latencies),
        }

        print(f"ONNX Inference Benchmark Results:")
        print(f"  Mean latency: {results['mean_latency_ms']:.2f} ms")
        print(f"  P95 latency: {results['p95_latency_ms']:.2f} ms")
        print(f"  Throughput: {results['throughput_samples_per_sec']:.1f} samples/sec")

        return results


def export_with_quantization(
    model_path: str,
    output_path: str = "models/student/student_quantized.onnx",
    max_length: int = 128,
) -> str:
    """
    Export model with dynamic quantization for even smaller size.

    Args:
        model_path: Path to the PyTorch model
        output_path: Path for quantized ONNX model
        max_length: Maximum sequence length

    Returns:
        Path to quantized model
    """
    try:
        from onnxruntime.quantization import quantize_dynamic, QuantType
    except ImportError:
        print("onnxruntime quantization tools required. Install with: pip install onnxruntime")
        return None

    # First export to regular ONNX
    base_output = output_path.replace("_quantized", "")
    exporter = ONNXExporter(model_path, base_output, max_length)
    exporter.load_model()
    exporter.export_onnx()

    # Apply dynamic quantization
    print("\nApplying dynamic quantization...")
    quantize_dynamic(
        base_output,
        output_path,
        weight_type=QuantType.QUInt8,
    )

    # Compare sizes
    base_size = os.path.getsize(base_output) / (1024 * 1024)
    quant_size = os.path.getsize(output_path) / (1024 * 1024)

    print(f"Original ONNX size: {base_size:.2f} MB")
    print(f"Quantized ONNX size: {quant_size:.2f} MB")
    print(f"Size reduction: {(1 - quant_size/base_size) * 100:.1f}%")

    return output_path


def load_config(config_path: str) -> Dict:
    """Load configuration from YAML file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser(description="Export Model to ONNX")
    parser.add_argument(
        "--model-path",
        type=str,
        default="models/student",
        help="Path to the PyTorch model",
    )
    parser.add_argument(
        "--output-path",
        type=str,
        default="models/student/student.onnx",
        help="Path for the ONNX model",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=128,
        help="Maximum sequence length",
    )
    parser.add_argument(
        "--quantize",
        action="store_true",
        help="Apply dynamic quantization",
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Run inference benchmark",
    )
    args = parser.parse_args()

    if args.quantize:
        # Export with quantization
        quant_path = args.output_path.replace(".onnx", "_quantized.onnx")
        export_with_quantization(args.model_path, quant_path, args.max_length)
    else:
        # Regular export
        exporter = ONNXExporter(
            model_path=args.model_path,
            output_path=args.output_path,
            max_length=args.max_length,
        )
        exporter.load_model()
        exporter.export_onnx()
        exporter.validate_onnx()

        if args.benchmark:
            exporter.benchmark_onnx()


if __name__ == "__main__":
    main()

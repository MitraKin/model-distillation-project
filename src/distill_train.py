"""
Knowledge Distillation Training Module
Distills knowledge from teacher (BERT) to student (DistilBERT) model.
Implements soft label distillation with temperature scaling.
"""

import os
import sys
import argparse
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
import mlflow
import numpy as np
from tqdm import tqdm
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)
from torch.cuda.amp import GradScaler, autocast

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent))
from src.data_loader import SST2DataLoader


class DistillationLoss(nn.Module):
    """
    Custom loss function for knowledge distillation.
    
    Combines:
    - Hard label loss: CrossEntropy with ground truth labels
    - Soft label loss: KL Divergence with teacher soft labels
    
    L = alpha * L_hard + (1 - alpha) * L_soft
    """

    def __init__(self, temperature: float = 4.0, alpha: float = 0.5):
        """
        Initialize distillation loss.

        Args:
            temperature: Temperature for softening probabilities (higher = softer)
            alpha: Weight for hard label loss (1-alpha for soft label loss)
        """
        super().__init__()
        self.temperature = temperature
        self.alpha = alpha
        self.ce_loss = nn.CrossEntropyLoss()
        self.kl_loss = nn.KLDivLoss(reduction="batchmean")

    def forward(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        labels: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict]:
        """
        Compute distillation loss.

        Args:
            student_logits: Logits from student model [batch, num_classes]
            teacher_logits: Logits from teacher model [batch, num_classes]
            labels: Ground truth labels [batch]

        Returns:
            Tuple of (total_loss, loss_components_dict)
        """
        # Hard label loss (student vs ground truth)
        hard_loss = self.ce_loss(student_logits, labels)

        # Soft label loss (student vs teacher)
        # Apply temperature scaling and compute KL divergence
        soft_student = F.log_softmax(student_logits / self.temperature, dim=-1)
        soft_teacher = F.softmax(teacher_logits / self.temperature, dim=-1)
        soft_loss = self.kl_loss(soft_student, soft_teacher) * (self.temperature ** 2)

        # Combined loss
        total_loss = self.alpha * hard_loss + (1 - self.alpha) * soft_loss

        return total_loss, {
            "total_loss": total_loss.item(),
            "hard_loss": hard_loss.item(),
            "soft_loss": soft_loss.item(),
        }


class DistillationTrainer:
    """Trainer class for knowledge distillation."""

    def __init__(self, config: Dict):
        """
        Initialize the distillation trainer.

        Args:
            config: Training configuration dictionary
        """
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")

        # Set seed for reproducibility
        self._set_seed(config["training"]["seed"])

        # Initialize components
        self.teacher_model = None
        self.student_model = None
        self.tokenizer = None
        self.optimizer = None
        self.scheduler = None
        self.scaler = GradScaler() if config["training"]["fp16"] else None

        # Distillation loss
        self.criterion = DistillationLoss(
            temperature=config["distillation"]["temperature"],
            alpha=config["distillation"]["alpha"],
        )

        # Data loaders
        self.train_loader = None
        self.val_loader = None

        # Metrics tracking
        self.best_val_accuracy = 0.0
        self.training_history = {
            "train_loss": [],
            "train_hard_loss": [],
            "train_soft_loss": [],
            "val_loss": [],
            "val_accuracy": [],
            "val_f1": [],
        }

    def _set_seed(self, seed: int):
        """Set random seed for reproducibility."""
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        np.random.seed(seed)

    def setup_models(self):
        """Initialize teacher and student models."""
        teacher_config = self.config["teacher"]
        student_config = self.config["student"]
        num_labels = student_config["num_labels"]

        # Load teacher model
        print(f"Loading teacher model from: {teacher_config['model_path']}")
        self.teacher_model = AutoModelForSequenceClassification.from_pretrained(
            teacher_config["model_path"],
            num_labels=num_labels,
        )
        self.teacher_model.to(self.device)
        self.teacher_model.eval()  # Teacher is always in eval mode

        # Freeze teacher model
        for param in self.teacher_model.parameters():
            param.requires_grad = False

        # Load student model
        print(f"Loading student model: {student_config['name']}")
        self.student_model = AutoModelForSequenceClassification.from_pretrained(
            student_config["name"],
            num_labels=num_labels,
        )
        self.tokenizer = AutoTokenizer.from_pretrained(student_config["name"])
        self.student_model.to(self.device)

        # Print model comparison
        teacher_params = sum(p.numel() for p in self.teacher_model.parameters())
        student_params = sum(p.numel() for p in self.student_model.parameters())
        compression_ratio = teacher_params / student_params

        print(f"\n{'=' * 50}")
        print("Model Comparison:")
        print(f"  Teacher parameters: {teacher_params:,}")
        print(f"  Student parameters: {student_params:,}")
        print(f"  Compression ratio: {compression_ratio:.2f}x")
        print(f"  Parameter reduction: {(1 - 1/compression_ratio) * 100:.1f}%")
        print('=' * 50)

    def setup_data(self):
        """Setup data loaders."""
        data_module = SST2DataLoader(
            tokenizer_name=self.config["student"]["name"],
            max_length=self.config["data"]["max_length"],
            batch_size=self.config["training"]["batch_size"],
        )
        data_module.prepare_dataset()
        self.train_loader, self.val_loader = data_module.get_dataloaders()

        print(f"Train batches: {len(self.train_loader)}")
        print(f"Val batches: {len(self.val_loader)}")

    def setup_optimizer(self):
        """Setup optimizer and learning rate scheduler."""
        training_config = self.config["training"]

        # Optimizer (only for student model)
        # Cast to float to handle YAML parsing edge cases (e.g., '5e-5' as string)
        self.optimizer = torch.optim.AdamW(
            self.student_model.parameters(),
            lr=float(training_config["learning_rate"]),
            weight_decay=float(training_config["weight_decay"]),
        )

        # Scheduler
        num_training_steps = len(self.train_loader) * training_config["epochs"]
        num_warmup_steps = int(num_training_steps * training_config["warmup_ratio"])

        self.scheduler = get_linear_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=num_warmup_steps,
            num_training_steps=num_training_steps,
        )

    def train_epoch(self, epoch: int) -> Dict:
        """
        Train for one epoch using distillation.

        Args:
            epoch: Current epoch number

        Returns:
            Dictionary with average training losses
        """
        self.student_model.train()
        total_loss = 0.0
        total_hard_loss = 0.0
        total_soft_loss = 0.0
        num_batches = len(self.train_loader)

        progress_bar = tqdm(self.train_loader, desc=f"Epoch {epoch + 1} [Distill]")

        for batch in progress_bar:
            # Move batch to device
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)
            labels = batch["label"].to(self.device)

            # Get teacher predictions (no gradient)
            with torch.no_grad():
                teacher_outputs = self.teacher_model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                )
                teacher_logits = teacher_outputs.logits

            # Forward pass with mixed precision
            if self.config["training"]["fp16"]:
                with autocast():
                    student_outputs = self.student_model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                    )
                    student_logits = student_outputs.logits

                    # Compute distillation loss
                    loss, loss_components = self.criterion(
                        student_logits, teacher_logits, labels
                    )

                # Backward pass
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                student_outputs = self.student_model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                )
                student_logits = student_outputs.logits

                loss, loss_components = self.criterion(
                    student_logits, teacher_logits, labels
                )
                loss.backward()
                self.optimizer.step()

            self.scheduler.step()
            self.optimizer.zero_grad()

            total_loss += loss_components["total_loss"]
            total_hard_loss += loss_components["hard_loss"]
            total_soft_loss += loss_components["soft_loss"]

            progress_bar.set_postfix({
                "loss": f"{loss_components['total_loss']:.4f}",
                "hard": f"{loss_components['hard_loss']:.4f}",
                "soft": f"{loss_components['soft_loss']:.4f}",
            })

        return {
            "total_loss": total_loss / num_batches,
            "hard_loss": total_hard_loss / num_batches,
            "soft_loss": total_soft_loss / num_batches,
        }

    @torch.no_grad()
    def evaluate(self) -> Dict:
        """
        Evaluate the student model on validation set.

        Returns:
            Dictionary with evaluation metrics
        """
        self.student_model.eval()
        total_loss = 0.0
        all_predictions = []
        all_labels = []

        progress_bar = tqdm(self.val_loader, desc="Evaluating")

        for batch in progress_bar:
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)
            labels = batch["label"].to(self.device)

            # Get teacher predictions
            teacher_outputs = self.teacher_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
            )

            # Get student predictions
            student_outputs = self.student_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
            )

            # Compute loss
            loss, _ = self.criterion(
                student_outputs.logits, teacher_outputs.logits, labels
            )
            total_loss += loss.item()

            predictions = torch.argmax(student_outputs.logits, dim=-1)
            all_predictions.extend(predictions.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

        avg_loss = total_loss / len(self.val_loader)
        accuracy = accuracy_score(all_labels, all_predictions)
        f1 = f1_score(all_labels, all_predictions, average="weighted")
        conf_matrix = confusion_matrix(all_labels, all_predictions)

        return {
            "loss": avg_loss,
            "accuracy": accuracy,
            "f1": f1,
            "confusion_matrix": conf_matrix,
        }

    def save_model(self, path: str):
        """Save the student model and tokenizer."""
        os.makedirs(path, exist_ok=True)
        self.student_model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)
        print(f"Student model saved to {path}")

    def train(self):
        """Run the complete distillation training loop."""
        # Setup MLflow
        mlflow.set_tracking_uri(self.config["mlflow"]["tracking_uri"])
        mlflow.set_experiment(self.config["mlflow"]["experiment_name"])

        with mlflow.start_run(run_name="distillation-training"):
            # Log config
            mlflow.log_params({
                "student_model": self.config["student"]["name"],
                "teacher_model_path": self.config["teacher"]["model_path"],
                "temperature": self.config["distillation"]["temperature"],
                "alpha": self.config["distillation"]["alpha"],
                "batch_size": self.config["training"]["batch_size"],
                "learning_rate": self.config["training"]["learning_rate"],
                "epochs": self.config["training"]["epochs"],
                "max_length": self.config["data"]["max_length"],
            })

            # Setup
            self.setup_models()
            self.setup_data()
            self.setup_optimizer()

            # Training loop
            for epoch in range(self.config["training"]["epochs"]):
                print(f"\n{'=' * 50}")
                print(f"Epoch {epoch + 1}/{self.config['training']['epochs']}")
                print('=' * 50)

                # Train
                train_losses = self.train_epoch(epoch)
                self.training_history["train_loss"].append(train_losses["total_loss"])
                self.training_history["train_hard_loss"].append(train_losses["hard_loss"])
                self.training_history["train_soft_loss"].append(train_losses["soft_loss"])

                # Evaluate
                eval_metrics = self.evaluate()
                self.training_history["val_loss"].append(eval_metrics["loss"])
                self.training_history["val_accuracy"].append(eval_metrics["accuracy"])
                self.training_history["val_f1"].append(eval_metrics["f1"])

                # Log metrics
                mlflow.log_metrics({
                    "train_loss": train_losses["total_loss"],
                    "train_hard_loss": train_losses["hard_loss"],
                    "train_soft_loss": train_losses["soft_loss"],
                    "val_loss": eval_metrics["loss"],
                    "val_accuracy": eval_metrics["accuracy"],
                    "val_f1": eval_metrics["f1"],
                }, step=epoch)

                print(f"\nTrain Loss: {train_losses['total_loss']:.4f}")
                print(f"  Hard Loss: {train_losses['hard_loss']:.4f}")
                print(f"  Soft Loss: {train_losses['soft_loss']:.4f}")
                print(f"Val Loss: {eval_metrics['loss']:.4f}")
                print(f"Val Accuracy: {eval_metrics['accuracy']:.4f}")
                print(f"Val F1: {eval_metrics['f1']:.4f}")

                # Save best model
                if eval_metrics["accuracy"] > self.best_val_accuracy:
                    self.best_val_accuracy = eval_metrics["accuracy"]
                    self.save_model(self.config["output"]["model_dir"])
                    mlflow.log_metric("best_val_accuracy", self.best_val_accuracy)

            # Log final metrics
            mlflow.log_metric("final_val_accuracy", eval_metrics["accuracy"])
            mlflow.log_metric("final_val_f1", eval_metrics["f1"])

            print(f"\n{'=' * 50}")
            print("Distillation Complete!")
            print(f"Best Student Validation Accuracy: {self.best_val_accuracy:.4f}")
            print('=' * 50)

        return self.training_history


def load_config(config_path: str) -> Dict:
    """Load configuration from YAML file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser(description="Knowledge Distillation Training")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/distill.yaml",
        help="Path to distillation configuration",
    )
    args = parser.parse_args()

    # Load config
    config = load_config(args.config)
    print(f"Loaded config from {args.config}")
    print(f"Temperature: {config['distillation']['temperature']}")
    print(f"Alpha: {config['distillation']['alpha']}")

    # Train
    trainer = DistillationTrainer(config)
    history = trainer.train()

    print("\nDistillation Training History:")
    for key, values in history.items():
        print(f"  {key}: {[f'{v:.4f}' for v in values]}")


if __name__ == "__main__":
    main()

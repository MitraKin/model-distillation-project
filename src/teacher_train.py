"""
Teacher Model Training Module
Trains BERT-base-uncased as the teacher model for knowledge distillation.
"""

import os
import sys
import argparse
from pathlib import Path
from typing import Dict, Optional

import torch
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


class TeacherTrainer:
    """Trainer class for the teacher model."""

    def __init__(self, config: Dict):
        """
        Initialize the trainer with configuration.

        Args:
            config: Training configuration dictionary
        """
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")

        # Set seed for reproducibility
        self._set_seed(config["training"]["seed"])

        # Initialize components
        self.model = None
        self.tokenizer = None
        self.optimizer = None
        self.scheduler = None
        self.scaler = GradScaler() if config["training"]["fp16"] else None

        # Data loaders
        self.train_loader = None
        self.val_loader = None

        # Metrics tracking
        self.best_val_accuracy = 0.0
        self.training_history = {
            "train_loss": [],
            "val_loss": [],
            "val_accuracy": [],
            "val_f1": [],
        }

    def _set_seed(self, seed: int):
        """Set random seed for reproducibility."""
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        np.random.seed(seed)

    def setup_model(self):
        """Initialize the teacher model and tokenizer."""
        model_name = self.config["model"]["name"]
        num_labels = self.config["model"]["num_labels"]

        print(f"Loading model: {model_name}")
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            num_labels=num_labels,
        )
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model.to(self.device)

        # Print model info
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        print(f"Total parameters: {total_params:,}")
        print(f"Trainable parameters: {trainable_params:,}")

    def setup_data(self):
        """Setup data loaders."""
        data_module = SST2DataLoader(
            tokenizer_name=self.config["model"]["name"],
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

        # Optimizer
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=training_config["learning_rate"],
            weight_decay=training_config["weight_decay"],
        )

        # Scheduler
        num_training_steps = len(self.train_loader) * training_config["epochs"]
        num_warmup_steps = int(num_training_steps * training_config["warmup_ratio"])

        self.scheduler = get_linear_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=num_warmup_steps,
            num_training_steps=num_training_steps,
        )

    def train_epoch(self, epoch: int) -> float:
        """
        Train for one epoch.

        Args:
            epoch: Current epoch number

        Returns:
            Average training loss
        """
        self.model.train()
        total_loss = 0.0
        num_batches = len(self.train_loader)

        progress_bar = tqdm(self.train_loader, desc=f"Epoch {epoch + 1} [Train]")

        for batch in progress_bar:
            # Move batch to device
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)
            labels = batch["label"].to(self.device)

            # Forward pass with mixed precision
            if self.config["training"]["fp16"]:
                with autocast():
                    outputs = self.model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        labels=labels,
                    )
                    loss = outputs.loss

                # Backward pass
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                )
                loss = outputs.loss
                loss.backward()
                self.optimizer.step()

            self.scheduler.step()
            self.optimizer.zero_grad()

            total_loss += loss.item()
            progress_bar.set_postfix({"loss": f"{loss.item():.4f}"})

        avg_loss = total_loss / num_batches
        return avg_loss

    @torch.no_grad()
    def evaluate(self) -> Dict:
        """
        Evaluate the model on validation set.

        Returns:
            Dictionary with evaluation metrics
        """
        self.model.eval()
        total_loss = 0.0
        all_predictions = []
        all_labels = []

        progress_bar = tqdm(self.val_loader, desc="Evaluating")

        for batch in progress_bar:
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)
            labels = batch["label"].to(self.device)

            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
            )

            total_loss += outputs.loss.item()
            predictions = torch.argmax(outputs.logits, dim=-1)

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
        """Save the model and tokenizer."""
        os.makedirs(path, exist_ok=True)
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)
        print(f"Model saved to {path}")

    def train(self):
        """Run the complete training loop."""
        # Setup MLflow
        mlflow.set_tracking_uri(self.config["mlflow"]["tracking_uri"])
        mlflow.set_experiment(self.config["mlflow"]["experiment_name"])

        with mlflow.start_run(run_name="teacher-training"):
            # Log config
            mlflow.log_params({
                "model_name": self.config["model"]["name"],
                "batch_size": self.config["training"]["batch_size"],
                "learning_rate": self.config["training"]["learning_rate"],
                "epochs": self.config["training"]["epochs"],
                "max_length": self.config["data"]["max_length"],
            })

            # Setup
            self.setup_model()
            self.setup_data()
            self.setup_optimizer()

            # Training loop
            for epoch in range(self.config["training"]["epochs"]):
                print(f"\n{'=' * 50}")
                print(f"Epoch {epoch + 1}/{self.config['training']['epochs']}")
                print('=' * 50)

                # Train
                train_loss = self.train_epoch(epoch)
                self.training_history["train_loss"].append(train_loss)

                # Evaluate
                eval_metrics = self.evaluate()
                self.training_history["val_loss"].append(eval_metrics["loss"])
                self.training_history["val_accuracy"].append(eval_metrics["accuracy"])
                self.training_history["val_f1"].append(eval_metrics["f1"])

                # Log metrics
                mlflow.log_metrics({
                    "train_loss": train_loss,
                    "val_loss": eval_metrics["loss"],
                    "val_accuracy": eval_metrics["accuracy"],
                    "val_f1": eval_metrics["f1"],
                }, step=epoch)

                print(f"\nTrain Loss: {train_loss:.4f}")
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
            print(f"Training Complete!")
            print(f"Best Validation Accuracy: {self.best_val_accuracy:.4f}")
            print('=' * 50)

        return self.training_history


def load_config(config_path: str) -> Dict:
    """Load configuration from YAML file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser(description="Train Teacher Model")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/train.yaml",
        help="Path to training configuration",
    )
    args = parser.parse_args()

    # Load config
    config = load_config(args.config)
    print(f"Loaded config from {args.config}")

    # Train
    trainer = TeacherTrainer(config)
    history = trainer.train()

    print("\nTraining History:")
    for key, values in history.items():
        print(f"  {key}: {values}")


if __name__ == "__main__":
    main()

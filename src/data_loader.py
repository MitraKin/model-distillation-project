"""
Data Loader Module for Model Distillation Pipeline
Handles dataset loading, preprocessing, and tokenization for SST-2 sentiment classification.
"""

import os
from typing import Dict, Optional, Tuple

import torch
from datasets import load_dataset, DatasetDict
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, PreTrainedTokenizer


class SST2DataLoader:
    """Data loader for SST-2 sentiment classification dataset."""

    def __init__(
        self,
        tokenizer_name: str = "bert-base-uncased",
        max_length: int = 128,
        batch_size: int = 32,
        num_workers: int = 0,  # Set to 0 for Windows compatibility
        cache_dir: Optional[str] = "data/processed",
    ):
        """
        Initialize the data loader.

        Args:
            tokenizer_name: Name of the tokenizer to use
            max_length: Maximum sequence length
            batch_size: Batch size for data loaders
            num_workers: Number of workers for data loading
            cache_dir: Directory to cache processed data
        """
        self.tokenizer_name = tokenizer_name
        self.max_length = max_length
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.cache_dir = cache_dir

        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        self.dataset: Optional[DatasetDict] = None
        self.tokenized_dataset: Optional[DatasetDict] = None

    def load_dataset(self) -> DatasetDict:
        """Load the SST-2 dataset from HuggingFace."""
        print("Loading SST-2 dataset...")
        self.dataset = load_dataset("glue", "sst2")
        print(f"Dataset loaded: {self.dataset}")
        return self.dataset

    def preprocess_function(self, examples: Dict) -> Dict:
        """
        Tokenize and preprocess the examples.

        Args:
            examples: Dictionary containing 'sentence' and 'label' keys

        Returns:
            Dictionary with tokenized inputs
        """
        return self.tokenizer(
            examples["sentence"],
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors=None,
        )

    def prepare_dataset(self) -> DatasetDict:
        """
        Prepare the dataset by tokenizing all splits.

        Returns:
            Tokenized DatasetDict
        """
        if self.dataset is None:
            self.load_dataset()

        print("Tokenizing dataset...")
        self.tokenized_dataset = self.dataset.map(
            self.preprocess_function,
            batched=True,
            remove_columns=["sentence", "idx"],
            desc="Tokenizing",
        )

        # Set format for PyTorch
        self.tokenized_dataset.set_format(
            type="torch",
            columns=["input_ids", "attention_mask", "label"],
        )

        return self.tokenized_dataset

    def get_train_dataloader(self) -> DataLoader:
        """Get the training data loader."""
        if self.tokenized_dataset is None:
            self.prepare_dataset()

        return DataLoader(
            self.tokenized_dataset["train"],
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True,
        )

    def get_val_dataloader(self) -> DataLoader:
        """Get the validation data loader."""
        if self.tokenized_dataset is None:
            self.prepare_dataset()

        return DataLoader(
            self.tokenized_dataset["validation"],
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
        )

    def get_dataloaders(self) -> Tuple[DataLoader, DataLoader]:
        """
        Get both training and validation data loaders.

        Returns:
            Tuple of (train_dataloader, val_dataloader)
        """
        return self.get_train_dataloader(), self.get_val_dataloader()

    def get_tokenizer(self) -> PreTrainedTokenizer:
        """Get the tokenizer."""
        return self.tokenizer

    def get_num_labels(self) -> int:
        """Get the number of labels in the dataset."""
        return 2  # SST-2 is binary sentiment classification

    def get_dataset_info(self) -> Dict:
        """Get information about the dataset."""
        if self.dataset is None:
            self.load_dataset()

        return {
            "name": "SST-2",
            "task": "Binary Sentiment Classification",
            "num_labels": 2,
            "label_names": ["negative", "positive"],
            "train_size": len(self.dataset["train"]),
            "val_size": len(self.dataset["validation"]),
            "max_length": self.max_length,
        }


def create_data_module(
    tokenizer_name: str = "bert-base-uncased",
    max_length: int = 128,
    batch_size: int = 32,
) -> SST2DataLoader:
    """
    Factory function to create a data module.

    Args:
        tokenizer_name: Name of the tokenizer
        max_length: Maximum sequence length
        batch_size: Batch size

    Returns:
        Configured SST2DataLoader instance
    """
    data_module = SST2DataLoader(
        tokenizer_name=tokenizer_name,
        max_length=max_length,
        batch_size=batch_size,
    )
    data_module.prepare_dataset()
    return data_module


if __name__ == "__main__":
    # Test the data loader
    data_loader = create_data_module()
    print("\nDataset Info:")
    for key, value in data_loader.get_dataset_info().items():
        print(f"  {key}: {value}")

    train_dl, val_dl = data_loader.get_dataloaders()
    print(f"\nTrain batches: {len(train_dl)}")
    print(f"Val batches: {len(val_dl)}")

    # Test a batch
    batch = next(iter(train_dl))
    print(f"\nBatch keys: {batch.keys()}")
    print(f"Input shape: {batch['input_ids'].shape}")
    print(f"Labels shape: {batch['label'].shape}")

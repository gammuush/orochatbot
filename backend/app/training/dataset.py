"""
Afaan Oromo PyTorch Dataset loader for Seq2Seq fine-tuning.
"""

import json
from pathlib import Path
from typing import Dict, List, Tuple, Any
import torch
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizer

from app.preprocessing.normalizer import AfaanOromoNormalizer
from app.utils.logger import logger


class AfaanOromoDataset(Dataset):
    """
    PyTorch Dataset for Afaan Oromo question-response pairs.
    Standardizes inputs for sequence-to-sequence model training.
    """

    def __init__(
        self,
        data_path: str,
        tokenizer: PreTrainedTokenizer,
        max_input_length: int = 512,
        max_output_length: int = 256,
    ):
        """
        Initialize the dataset.

        Args:
            data_path: Path to the JSON training dataset.
            tokenizer: Pretrained Hugging Face tokenizer.
            max_input_length: Max sequence length for prompt.
            max_output_length: Max sequence length for response.
        """
        self.tokenizer = tokenizer
        self.max_input_length = max_input_length
        self.max_output_length = max_output_length
        self.normalizer = AfaanOromoNormalizer(lowercase=True)

        logger.info(f"Loading training dataset from {data_path}...")
        with open(data_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        self.conversations = data.get("conversations", [])
        logger.info(f"Loaded {len(self.conversations)} sequence-to-sequence pairs.")

    def __len__(self) -> int:
        return len(self.conversations)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item = self.conversations[idx]
        
        # Preprocess both components
        question = self.normalizer.normalize(item["question"])
        response = self.normalizer.normalize(item["response"])

        # Tokenize source sequence
        tokenized_inputs = self.tokenizer(
            question,
            max_length=self.max_input_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )

        # Tokenize target sequence
        tokenized_targets = self.tokenizer(
            response,
            max_length=self.max_output_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )

        # PyTorch sequence-to-sequence structure
        # Replace pad tokens in labels with -100 so they are ignored by PyTorch CrossEntropyLoss
        labels = tokenized_targets["input_ids"].squeeze(0)
        labels[labels == self.tokenizer.pad_token_id] = -100

        return {
            "input_ids": tokenized_inputs["input_ids"].squeeze(0),
            "attention_mask": tokenized_inputs["attention_mask"].squeeze(0),
            "labels": labels
        }


def get_data_collator(tokenizer: PreTrainedTokenizer):
    """
    Returns a custom data collator for dynamic padding of sequence-to-sequence batches.
    """
    def collator(features: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        batch_input_ids = torch.stack([f["input_ids"] for f in features])
        batch_attention_mask = torch.stack([f["attention_mask"] for f in features])
        batch_labels = torch.stack([f["labels"] for f in features])

        return {
            "input_ids": batch_input_ids,
            "attention_mask": batch_attention_mask,
            "labels": batch_labels
        }
    return collator

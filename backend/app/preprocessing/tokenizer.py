"""
Afaan Oromo tokenizer wrapper.

Wraps the Hugging Face tokenizer with Afaan Oromo-specific
preprocessing and post-processing steps.
"""

import re
from typing import Optional
from transformers import AutoTokenizer

from app.utils.logger import logger


class AfaanOromoTokenizer:
    """
    Tokenizer specialized for Afaan Oromo text.

    Wraps a multilingual tokenizer (XLM-RoBERTa) and adds
    Afaan Oromo-specific tokenization rules.
    """

    # Afaan Oromo digraphs that should be treated as single units
    DIGRAPHS = ["ch", "dh", "ny", "ph", "sh"]

    # Common Afaan Oromo suffixes for morphological awareness
    SUFFIXES = [
        "oota", "ummaa", "ina", "tii", "dhaan",
        "tti", "rra", "ssa", "iin", "aan",
        "een", "oon", "uun", "atti", "etti",
    ]

    def __init__(self, model_name: str = "xlm-roberta-base"):
        """
        Initialize with a pretrained multilingual tokenizer.

        Args:
            model_name: Hugging Face model identifier.
        """
        self.model_name = model_name
        self._tokenizer = None

    @property
    def tokenizer(self):
        """Lazy-load the tokenizer."""
        if self._tokenizer is None:
            logger.info(f"Loading tokenizer: {self.model_name}")
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            logger.info("Tokenizer loaded successfully")
        return self._tokenizer

    def tokenize(
        self,
        text: str,
        max_length: int = 512,
        padding: str = "max_length",
        truncation: bool = True,
        return_tensors: Optional[str] = "pt",
    ) -> dict:
        """
        Tokenize text for model input.

        Args:
            text: Input text to tokenize.
            max_length: Maximum sequence length.
            padding: Padding strategy.
            truncation: Whether to truncate long sequences.
            return_tensors: Output tensor format ("pt" for PyTorch).

        Returns:
            Dictionary with input_ids, attention_mask, etc.
        """
        encoded = self.tokenizer(
            text,
            max_length=max_length,
            padding=padding,
            truncation=truncation,
            return_tensors=return_tensors,
        )
        return encoded

    def decode(self, token_ids, skip_special_tokens: bool = True) -> str:
        """
        Decode token IDs back to text.

        Args:
            token_ids: Token ID tensor or list.
            skip_special_tokens: Whether to skip special tokens.

        Returns:
            Decoded text string.
        """
        return self.tokenizer.decode(token_ids, skip_special_tokens=skip_special_tokens)

    def batch_tokenize(
        self,
        texts: list[str],
        max_length: int = 512,
        padding: str = "max_length",
        truncation: bool = True,
        return_tensors: Optional[str] = "pt",
    ) -> dict:
        """
        Tokenize a batch of texts.

        Args:
            texts: List of input texts.
            max_length: Maximum sequence length.
            padding: Padding strategy.
            truncation: Whether to truncate.
            return_tensors: Output tensor format.

        Returns:
            Batch-encoded dictionary.
        """
        encoded = self.tokenizer(
            texts,
            max_length=max_length,
            padding=padding,
            truncation=truncation,
            return_tensors=return_tensors,
        )
        return encoded

    def get_vocab_size(self) -> int:
        """Return the vocabulary size."""
        return len(self.tokenizer)

    def analyze_morphology(self, word: str) -> dict:
        """
        Basic morphological analysis for Afaan Oromo words.

        Args:
            word: Single word to analyze.

        Returns:
            Dictionary with stem, suffix, and digraph info.
        """
        word_lower = word.lower()
        result = {
            "original": word,
            "stem": word_lower,
            "suffix": None,
            "has_digraph": False,
            "digraphs_found": [],
        }

        # Check for digraphs
        for dg in self.DIGRAPHS:
            if dg in word_lower:
                result["has_digraph"] = True
                result["digraphs_found"].append(dg)

        # Find longest matching suffix
        for suffix in sorted(self.SUFFIXES, key=len, reverse=True):
            if word_lower.endswith(suffix) and len(word_lower) > len(suffix):
                result["stem"] = word_lower[: -len(suffix)]
                result["suffix"] = suffix
                break

        return result

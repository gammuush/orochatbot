"""
Afaan Oromo preprocessing pipeline.

Combines normalization, morph-analysis, and tokenization into a
single unified interface.
"""

from typing import Any, Union, Dict, List
from app.preprocessing.normalizer import AfaanOromoNormalizer
from app.preprocessing.tokenizer import AfaanOromoTokenizer
from app.utils.logger import logger


class PreprocessingPipeline:
    """
    Unified preprocessing pipeline for Afaan Oromo text.
    Handles raw text normalization, tokenization, and metadata extraction.
    """

    def __init__(self, model_name: str = "xlm-roberta-base", lowercase: bool = True):
        """
        Initialize pipeline components.
        """
        logger.info("Initializing Afaan Oromo preprocessing pipeline...")
        self.normalizer = AfaanOromoNormalizer(lowercase=lowercase)
        self.tokenizer = AfaanOromoTokenizer(model_name=model_name)
        logger.info("Pipeline initialized successfully.")

    def preprocess_single(self, text: str, max_length: int = 512) -> Dict[str, Any]:
        """
        Preprocess a single raw string of Afaan Oromo text.

        Args:
            text: Raw input text.
            max_length: Maximum tokenization sequence length.

        Returns:
            Dictionary containing:
                - 'original': The raw input text.
                - 'normalized': The normalized text.
                - 'tokenized': PyTorch tensors (input_ids, attention_mask, etc.).
                - 'tokens': Visual list of decodable tokens.
                - 'morphology': Word-level morphological breakups.
        """
        if not text:
            return {
                "original": "",
                "normalized": "",
                "tokenized": {},
                "tokens": [],
                "morphology": []
            }

        # Step 1: Normalize text
        normalized = self.normalizer.normalize(text)

        # Step 2: Tokenize text
        tokenized = self.tokenizer.tokenize(normalized, max_length=max_length)

        # Step 3: Analyze words morphologically
        words = normalized.split()
        morphology = [self.tokenizer.analyze_morphology(w) for w in words]

        # Step 4: Extract visual tokens for debugging/explainability
        # Ensure we work with list of token IDs on CPU
        token_ids = tokenized["input_ids"][0].tolist()
        tokens = [self.tokenizer.decode([tid]) for tid in token_ids if tid != 1] # Skip pad tokens (usually 1 in XLM-R)

        return {
            "original": text,
            "normalized": normalized,
            "tokenized": tokenized,
            "tokens": tokens,
            "morphology": morphology
        }

    def preprocess_batch(self, texts: List[str], max_length: int = 512) -> Dict[str, Any]:
        """
        Preprocess a batch of raw text strings.

        Args:
            texts: List of raw input texts.
            max_length: Maximum tokenization sequence length.

        Returns:
            Batch tokenized inputs ready for model feeding.
        """
        normalized_texts = [self.normalizer.normalize(t) for t in texts]
        tokenized_batch = self.tokenizer.batch_tokenize(normalized_texts, max_length=max_length)
        return {
            "normalized_texts": normalized_texts,
            "tokenized": tokenized_batch
        }

"""
Afaan Oromo text normalizer.

Handles Unicode normalization, character standardization, and
Afaan Oromo-specific text cleaning rules.
"""

import re
import unicodedata
from typing import Optional


class AfaanOromoNormalizer:
    """
    Text normalizer specialized for Afaan Oromo language.

    Handles:
    - Unicode normalization (NFC)
    - Afaan Oromo-specific character mappings
    - Punctuation standardization
    - Whitespace normalization
    - Number handling
    """

    # Afaan Oromo special characters and their ASCII alternatives
    CHAR_MAPPINGS = {
        "'": "'",   # Right single quote to apostrophe
        "'": "'",   # Left single quote to apostrophe
        "\u2018": "'",
        "\u2019": "'",
        "\u201C": '"',
        "\u201D": '"',
        "\u2013": "-",  # En dash
        "\u2014": "-",  # Em dash
        "\u2026": "...",  # Ellipsis
    }

    # Common Afaan Oromo contractions and their expanded forms
    CONTRACTIONS = {
        "hin": "hin",
        "kan": "kan",
        "waan": "waan",
    }

    # Afaan Oromo-specific stop patterns to preserve
    PRESERVED_PATTERNS = [
        r"dh[aeiou]",  # Afaan Oromo 'dh' digraph
        r"ch[aeiou]",  # Afaan Oromo 'ch' digraph
        r"sh[aeiou]",  # Afaan Oromo 'sh' digraph
        r"ny[aeiou]",  # Afaan Oromo 'ny' digraph
        r"ph[aeiou]",  # Afaan Oromo 'ph' digraph
    ]

    def __init__(self, lowercase: bool = True, remove_diacritics: bool = False):
        """
        Initialize the normalizer.

        Args:
            lowercase: Whether to convert text to lowercase.
            remove_diacritics: Whether to remove diacritical marks.
        """
        self.lowercase = lowercase
        self.remove_diacritics = remove_diacritics

    def normalize(self, text: str) -> str:
        """
        Apply full normalization pipeline to text.

        Args:
            text: Raw input text.

        Returns:
            Normalized text string.
        """
        if not text or not text.strip():
            return ""

        # Step 1: Unicode normalization
        text = unicodedata.normalize("NFC", text)

        # Step 2: Apply character mappings
        for old, new in self.CHAR_MAPPINGS.items():
            text = text.replace(old, new)

        # Step 3: Remove diacritics if requested
        if self.remove_diacritics:
            text = self._remove_diacritics(text)

        # Step 4: Normalize whitespace
        text = self._normalize_whitespace(text)

        # Step 5: Standardize punctuation
        text = self._standardize_punctuation(text)

        # Step 6: Lowercase if requested
        if self.lowercase:
            text = text.lower()

        # Step 7: Final whitespace cleanup
        text = text.strip()

        return text

    def _remove_diacritics(self, text: str) -> str:
        """Remove diacritical marks from text."""
        nfkd = unicodedata.normalize("NFKD", text)
        return "".join(c for c in nfkd if not unicodedata.combining(c))

    def _normalize_whitespace(self, text: str) -> str:
        """Collapse multiple whitespace characters into single spaces."""
        text = re.sub(r"\s+", " ", text)
        text = re.sub(r"\n+", "\n", text)
        return text

    def _standardize_punctuation(self, text: str) -> str:
        """Standardize punctuation marks."""
        # Remove repeated punctuation (keep at most 1)
        text = re.sub(r"([.!?]){2,}", r"\1", text)
        # Add space after punctuation if missing
        text = re.sub(r"([.!?,;:])([^\s\d])", r"\1 \2", text)
        return text

    def normalize_for_training(self, text: str) -> str:
        """
        Apply training-specific normalization (more aggressive).

        Args:
            text: Raw input text.

        Returns:
            Aggressively normalized text for training.
        """
        text = self.normalize(text)
        # Remove URLs
        text = re.sub(r"https?://\S+", "", text)
        # Remove email addresses
        text = re.sub(r"\S+@\S+\.\S+", "", text)
        # Remove special characters (keep Afaan Oromo relevant ones)
        text = re.sub(r"[^\w\s'.!?,;:\-]", "", text)
        # Final cleanup
        text = re.sub(r"\s+", " ", text).strip()
        return text

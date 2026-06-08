"""
Afaan Oromo Chatbot evaluation suite.
Provides BLEU, ROUGE, and perplexity metrics tracking for validation reporting.
"""

import time
import math
from typing import Dict, Any, List
import torch
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from rouge import Rouge

from app.preprocessing.normalizer import AfaanOromoNormalizer
from app.utils.logger import logger


class ModelEvaluator:
    """
    Evaluator class for assessing the performance of Afaan Oromo responses
    against standard ground truth references.
    """

    def __init__(self):
        self.normalizer = AfaanOromoNormalizer(lowercase=True)
        self.rouge = Rouge()
        self.smoothing = SmoothingFunction().method1

    def calculate_bleu(self, reference: str, candidate: str) -> float:
        """
        Calculate BLEU score for a single reference and candidate pair.
        """
        ref_tokens = self.normalizer.normalize(reference).split()
        cand_tokens = self.normalizer.normalize(candidate).split()
        if not ref_tokens or not cand_tokens:
            return 0.0
        return float(sentence_bleu([ref_tokens], cand_tokens, smoothing_function=self.smoothing))

    def calculate_rouge(self, reference: str, candidate: str) -> Dict[str, Any]:
        """
        Calculate ROUGE-1, ROUGE-2, and ROUGE-L scores.
        """
        ref_clean = self.normalizer.normalize(reference)
        cand_clean = self.normalizer.normalize(candidate)
        
        if not ref_clean.strip() or not cand_clean.strip():
            return {
                "rouge-1": {"f": 0.0, "p": 0.0, "r": 0.0},
                "rouge-2": {"f": 0.0, "p": 0.0, "r": 0.0},
                "rouge-l": {"f": 0.0, "p": 0.0, "r": 0.0}
            }
        
        try:
            scores = self.rouge.get_scores(cand_clean, ref_clean)[0]
            return scores
        except Exception as e:
            logger.error(f"Error calculating ROUGE score: {str(e)}")
            return {
                "rouge-1": {"f": 0.0, "p": 0.0, "r": 0.0},
                "rouge-2": {"f": 0.0, "p": 0.0, "r": 0.0},
                "rouge-l": {"f": 0.0, "p": 0.0, "r": 0.0}
            }

    def evaluate_predictions(
        self,
        references: List[str],
        predictions: List[str],
        losses: List[float] = None
    ) -> Dict[str, Any]:
        """
        Evaluate full prediction logs against standard metrics.

        Args:
            references: List of target answers.
            predictions: List of generated model responses.
            losses: Prediction cross-entropy values (optional, for perplexity).

        Returns:
            Dictionary containing aggregated evaluation outcomes.
        """
        start_time = time.time()
        total_samples = len(references)
        
        if total_samples == 0:
            return {
                "bleu_score": 0.0,
                "rouge_scores": {},
                "perplexity": 0.0,
                "accuracy": 0.0,
                "f1_score": 0.0,
                "total_samples": 0,
                "evaluation_time_seconds": 0.0
            }

        bleu_scores = []
        rouge_1_f = []
        rouge_2_f = []
        rouge_l_f = []
        exact_matches = 0

        for ref, pred in zip(references, predictions):
            # Calculate BLEU
            bleu = self.calculate_bleu(ref, pred)
            bleu_scores.append(bleu)

            # Calculate ROUGE
            r_scores = self.calculate_rouge(ref, pred)
            rouge_1_f.append(r_scores["rouge-1"]["f"])
            rouge_2_f.append(r_scores["rouge-2"]["f"])
            rouge_l_f.append(r_scores["rouge-l"]["f"])

            # Exact match (normalized)
            if self.normalizer.normalize(ref) == self.normalizer.normalize(pred):
                exact_matches += 1

        # Calculate perplexity if cross-entropy losses are supplied
        perplexity = 0.0
        if losses:
            avg_loss = sum(losses) / len(losses)
            perplexity = math.exp(avg_loss) if avg_loss < 700 else float('inf')

        elapsed_time = time.time() - start_time
        
        # Build aggregate metric results
        avg_bleu = sum(bleu_scores) / total_samples
        avg_r1 = sum(rouge_1_f) / total_samples
        avg_r2 = sum(rouge_2_f) / total_samples
        avg_rl = sum(rouge_l_f) / total_samples
        accuracy = exact_matches / total_samples

        # Approximate lexical F1
        f1_approx = (2 * avg_bleu * avg_r1) / (avg_bleu + avg_r1 + 1e-9)

        return {
            "bleu_score": round(avg_bleu, 4),
            "rouge_scores": {
                "rouge-1": round(avg_r1, 4),
                "rouge-2": round(avg_r2, 4),
                "rouge-l": round(avg_rl, 4)
            },
            "perplexity": round(perplexity, 4),
            "accuracy": round(accuracy, 4),
            "f1_score": round(f1_approx, 4),
            "total_samples": total_samples,
            "evaluation_time_seconds": round(elapsed_time, 2)
        }

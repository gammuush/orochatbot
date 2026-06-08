"""
Afaan Oromo chat model wrapper.

Uses a fine-tuned Transformer model (e.g. XLM-RoBERTa Sequence-to-Sequence or
Encoder-Decoder) for generating responses, with a semantic-similarity retrieval
fallback if fine-tuned weights are not yet compiled.
"""

import os
import json
import time
import torch
import numpy as np
from pathlib import Path
from typing import Tuple, Dict, Any, List, Optional
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, AutoModel

from app.config import get_settings
from app.preprocessing.pipeline import PreprocessingPipeline
from app.utils.logger import logger


class AfaanOromoChatModel:
    """
    Chat model wrapper for Afaan Oromo conversational AI.
    Integrates semantic matching fallback and full Seq2Seq generative pipelines.
    """

    def __init__(self):
        self.settings = get_settings()
        self.pipeline = PreprocessingPipeline(model_name=self.settings.MODEL_NAME)
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Using device for chat model: {self.device}")

        self.model = None
        self.tokenizer = None
        
        # Fallback Semantic Engine Data
        self.faq_questions: List[str] = []
        self.faq_responses: List[str] = []
        self.faq_embeddings: Optional[np.ndarray] = None
        self.embed_model = None
        self.embed_tokenizer = None

        self.load_model()

    def load_model(self) -> None:
        """
        Attempts to load the fine-tuned Seq2Seq model.
        If not found, loads raw sentence similarity fallback components.
        """
        model_path = self.settings.MODEL_PATH
        if os.path.exists(model_path) and os.path.exists(os.path.join(model_path, "config.json")):
            try:
                logger.info(f"Attempting to load fine-tuned Seq2Seq model from {model_path}...")
                self.tokenizer = AutoTokenizer.from_pretrained(model_path)
                self.model = AutoModelForSeq2SeqLM.from_pretrained(model_path).to(self.device)
                self.model.eval()
                logger.info("Fine-tuned Seq2Seq model loaded successfully.")
                return
            except Exception as e:
                logger.error(f"Failed to load fine-tuned Seq2Seq model: {str(e)}. Falling back to semantic search.")
        
        # Fallback path if no model trained yet
        logger.info("No fine-tuned model found. Initializing high-performance semantic retrieval fallback.")
        self._init_semantic_fallback()

    def _init_semantic_fallback(self) -> None:
        """
        Initialize semantic similarity matching using the multilingual model.
        Loads QA data and calculates document embeddings to serve answers.
        """
        # Load raw dataset for retrieval
        data_path = Path(self.settings.TRAINING_DATA_PATH)
        if not data_path.exists():
            # Create a basic seed Q&A dataset if none exists, to prevent crashing
            data_dir = data_path.parent
            data_dir.mkdir(parents=True, exist_ok=True)
            seed_data = {
                "dataset_name": "Afaan Oromo Chatbot Seed Dataset",
                "language": "om",
                "conversations": [
                    {"question": "Akkam?", "response": "Akkam! Ani gargaaraa kee ti. Maal sii gochuu danda'a?"},
                    {"question": "Akkam jirtu?", "response": "Fayyasa, isin akkam? Maal gargaaraa isinii ta'u?"},
                    {"question": "Maqaan kee eenyu?", "response": "Maqaan koo OroBot jedhama. Ani chatbot Afaan Oromo ti."},
                    {"question": "Maal hojjetta?", "response": "Ani gaaffilee kee deebisuu fi Afaan Oromoon si waliin haasa'uuf nan gargaara."},
                    {"question": "Afaan Oromo ni dubbattaa?", "response": "Eeyyee, ani Afaan Oromo sirriitti nan dubbadha fi nan gargaara."},
                    {"question": "Galatoomi", "response": "Eebbifami, waan tokko miti! Yoomiyyuu si gargaaruuf qophiidha."},
                    {"question": "Gargaarsi maali?", "response": "Ani waa'ee barnootaa, seenaa, teeknoolojii fi gaaffilee biroo irratti si gargaaruu nan danda'a."},
                    {"question": "Oduu haaraa maal qabda?", "response": "Oduu haaraa addaa hin qabu, garuu waa'ee maali baruu barbaaddu?"},
                    {"question": "Nagaa dha?", "response": "Eeyyee nagaa dha. Isin hoo akkam jirtu?"},
                    {"question": "Baga nagaan dhufte", "response": "Baga nagaan turtan! Maal sii gochuu danda'a?"}
                ]
            }
            with open(data_path, "w", encoding="utf-8") as f:
                json.dump(seed_data, f, ensure_ascii=False, indent=4)
            logger.info(f"Created seed conversations dataset at {data_path}")

        try:
            with open(data_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            
            conversations = data.get("conversations", [])
            self.faq_questions = [c["question"] for c in conversations]
            self.faq_responses = [c["response"] for c in conversations]
            
            logger.info(f"Loaded {len(self.faq_questions)} fallback conversational templates.")
            
            # Load embedding model (we use the base model as an encoder)
            logger.info(f"Loading embedding encoder: {self.settings.MODEL_NAME}")
            self.embed_tokenizer = AutoTokenizer.from_pretrained(self.settings.MODEL_NAME)
            self.embed_model = AutoModel.from_pretrained(self.settings.MODEL_NAME).to(self.device)
            self.embed_model.eval()
            
            # Precompute FAQ embeddings
            self._precompute_faq_embeddings()
            logger.info("Semantic retrieval fallback initialized and precomputed successfully.")
            
        except Exception as e:
            logger.critical(f"Failed to initialize semantic fallback: {str(e)}")
            # Ultra fallback (static string list)
            self.faq_questions = ["akkam"]
            self.faq_responses = ["Akkam! Ani OroBot dha. Maal sii gochuu danda'a?"]
            self.faq_embeddings = np.ones((1, 768))

    def _get_embeddings(self, texts: List[str]) -> np.ndarray:
        """Helper to get average pooled embeddings from the encoder model."""
        embeddings = []
        batch_size = 8
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i+batch_size]
            encoded = self.embed_tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=128,
                return_tensors="pt"
            ).to(self.device)
            
            with torch.no_grad():
                model_output = self.embed_model(**encoded)
                # Mean Pooling
                token_embeddings = model_output[0]
                input_mask_expanded = encoded['attention_mask'].unsqueeze(-1).expand(token_embeddings.size()).float()
                sum_embeddings = torch.sum(token_embeddings * input_mask_expanded, 1)
                sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)
                pooled = sum_embeddings / sum_mask
                embeddings.append(pooled.cpu().numpy())
                
        return np.vstack(embeddings)

    def _precompute_faq_embeddings(self) -> None:
        """Precompute embeddings for all template questions."""
        if self.faq_questions:
            self.faq_embeddings = self._get_embeddings(self.faq_questions)

    def generate_response(self, prompt: str, temperature: float = 0.7, max_length: int = 256) -> Tuple[str, float]:
        """
        Generates a chatbot response.

        Args:
            prompt: User message string.
            temperature: Generation temperature.
            max_length: Maximum tokens to generate.

        Returns:
            Tuple of (response_text, confidence_score).
        """
        # Step 1: Preprocess prompt
        preprocessed = self.pipeline.preprocess_single(prompt)
        normalized_prompt = preprocessed["normalized"]

        if not normalized_prompt:
            return "Maaloo, gaaffii kee gad-fageenyaan barreessi.", 0.0

        # Step 2: Check model status
        if self.model is not None:
            # Generative Seq2Seq Inference
            try:
                # Format with elementary school tutoring context instructions
                tutor_prompt = (
                    "Kutaa 4-8 Barataa: " + normalized_prompt + "\n"
                    "OroTutor (Gargaaraa Barannootaa): Akkuma friendly tutor, explain simply with analogies in Afaan Oromo: "
                )
                inputs = self.tokenizer(
                    tutor_prompt,
                    return_tensors="pt",
                    max_length=self.settings.MAX_INPUT_LENGTH,
                    truncation=True
                ).to(self.device)

                with torch.no_grad():
                    output_ids = self.model.generate(
                        **inputs,
                        max_length=max_length,
                        temperature=temperature,
                        do_sample=True if temperature > 0.0 else False,
                        top_p=self.settings.TOP_P,
                        top_k=self.settings.TOP_K,
                        pad_token_id=self.tokenizer.pad_token_id,
                        eos_token_id=self.tokenizer.eos_token_id
                    )

                response = self.tokenizer.decode(output_ids[0], skip_special_tokens=True)
                return response, 0.95
            except Exception as e:
                logger.error(f"Inference error in Seq2Seq model: {str(e)}. Using fallback similarity matching.")

        # Step 3: Semantic Fallback Retrieval Mode
        try:
            query_embedding = self._get_embeddings([normalized_prompt])
            # Compute cosine similarity
            # embeddings shape: [N, D], query: [1, D]
            dot_product = np.dot(self.faq_embeddings, query_embedding.T).squeeze()
            norm_faq = np.linalg.norm(self.faq_embeddings, axis=1)
            norm_query = np.linalg.norm(query_embedding)
            similarities = dot_product / (norm_faq * norm_query + 1e-9)

            best_idx = int(np.argmax(similarities))
            confidence = float(similarities[best_idx])

            # Apply a threshold to make response conversational and natural
            if confidence > 0.4:
                return self.faq_responses[best_idx], confidence
            else:
                # Default friendly fallback for out-of-domain queries
                return "Dhiifama, gaaffii kee sirriitti hin hubanne. Waa'ee biraa maal si gargaaruu danda'a?", 0.35
        except Exception as e:
            logger.error(f"Semantic matcher error: {str(e)}")
            return "Maaloo, xiqqoo booda irra deebi'ii yaali.", 0.0

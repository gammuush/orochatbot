"""
Fine-tuning execution engine for Afaan Oromo AI Chatbot.
Wraps the Hugging Face Trainer and manages asynchronous training execution.
"""

import os
import time
import threading
from pathlib import Path
from typing import Dict, Any, Optional

import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    EncoderDecoderModel,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments
)

from app.config import get_settings
from app.training.dataset import AfaanOromoDataset, get_data_collator
from app.utils.logger import logger

# Global state to keep track of any running training jobs
TRAINING_STATE = {
    "status": "idle",
    "current_epoch": 0,
    "total_epochs": 0,
    "loss": 0.0,
    "accuracy": 0.0,
    "start_time": 0.0,
    "elapsed_time_seconds": 0.0,
    "error": None
}


class ModelTrainer:
    """
    Manages loading the pretrained base model, building an EncoderDecoderModel
    for sequence-to-sequence response generation, and executing training.
    """

    def __init__(self, settings=None):
        self.settings = settings or get_settings()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self._thread = None

    def start_training_async(self, epochs: int = 10, batch_size: int = 16, learning_rate: float = 2e-5) -> None:
        """
        Triggers training inside a separate background thread.
        """
        global TRAINING_STATE
        if TRAINING_STATE["status"] == "running":
            logger.warning("Training job already in progress. Rejecting new request.")
            return

        TRAINING_STATE.update({
            "status": "running",
            "current_epoch": 0,
            "total_epochs": epochs,
            "loss": 0.0,
            "accuracy": 0.0,
            "start_time": time.time(),
            "elapsed_time_seconds": 0.0,
            "error": None
        })

        self._thread = threading.Thread(
            target=self._run_training_pipeline,
            args=(epochs, batch_size, learning_rate),
            daemon=True
        )
        self._thread.start()
        logger.info("Asynchronous training thread started successfully.")

    def _run_training_pipeline(self, epochs: int, batch_size: int, learning_rate: float) -> None:
        """
        Loads dataset, builds/fine-tunes seq2seq, saves final checkpoints.
        """
        global TRAINING_STATE
        try:
            logger.info("Initializing Hugging Face Sequence-to-Sequence environment...")
            
            # Load tokenizer
            tokenizer = AutoTokenizer.from_pretrained(self.settings.MODEL_NAME)

            # Load or build Seq2Seq model
            # Since XLM-RoBERTa is an encoder model, we utilize the EncoderDecoderModel framework
            # to pair it as both encoder and decoder for a Seq2Seq text generation task.
            logger.info(f"Constructing Encoder-Decoder network from base: {self.settings.MODEL_NAME}")
            
            # Use EncoderDecoderModel to synthesize sequence-to-sequence behavior
            model = EncoderDecoderModel.from_encoder_decoder_pretrained(
                self.settings.MODEL_NAME, 
                self.settings.MODEL_NAME
            )

            # Standardize special token configs for generation
            model.config.decoder_start_token_id = tokenizer.bos_token_id or tokenizer.cls_token_id
            model.config.pad_token_id = tokenizer.pad_token_id
            model.config.vocab_size = model.config.decoder.vocab_size

            # Load dataset
            dataset = AfaanOromoDataset(
                data_path=self.settings.TRAINING_DATA_PATH,
                tokenizer=tokenizer,
                max_input_length=self.settings.MAX_INPUT_LENGTH,
                max_output_length=self.settings.MAX_OUTPUT_LENGTH
            )

            # Split dataset into train and validation (90-10)
            train_size = int(0.9 * len(dataset))
            val_size = len(dataset) - train_size
            train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])

            output_dir = self.settings.MODEL_PATH
            Path(output_dir).mkdir(parents=True, exist_ok=True)

            logger.info(f"Setting up training arguments with output directory: {output_dir}")
            training_args = Seq2SeqTrainingArguments(
                output_dir=output_dir,
                per_device_train_batch_size=batch_size,
                per_device_eval_batch_size=batch_size,
                evaluation_strategy="epoch",
                save_strategy="epoch",
                learning_rate=learning_rate,
                num_train_epochs=epochs,
                logging_steps=10,
                save_total_limit=2,
                predict_with_generate=True,
                fp16=torch.cuda.is_available(),
                push_to_hub=False,
                report_to="none"
            )

            # Create trainer
            trainer = Seq2SeqTrainer(
                model=model,
                args=training_args,
                train_dataset=train_dataset,
                eval_dataset=val_dataset,
                tokenizer=tokenizer,
                data_collator=get_data_collator(tokenizer)
            )

            # Standard custom training listener callback
            class TrainingMonitorCallback:
                def on_epoch_end(self, args, state, control, **kwargs):
                    global TRAINING_STATE
                    TRAINING_STATE["current_epoch"] = int(state.epoch)
                    TRAINING_STATE["elapsed_time_seconds"] = time.time() - TRAINING_STATE["start_time"]
                    if state.log_history:
                        latest_log = state.log_history[-1]
                        TRAINING_STATE["loss"] = latest_log.get("loss", TRAINING_STATE["loss"])
                        TRAINING_STATE["accuracy"] = latest_log.get("eval_accuracy", TRAINING_STATE["accuracy"])
                    logger.info(f"Epoch {state.epoch} completed. Loss: {TRAINING_STATE['loss']:.4f}")

            trainer.add_callback(TrainingMonitorCallback())

            # Run training
            logger.info("Starting model fine-tuning process...")
            trainer.train()

            # Save final production artifacts
            logger.info(f"Saving final trained model checkpoint to {output_dir}...")
            trainer.save_model(output_dir)
            tokenizer.save_pretrained(output_dir)

            # Mark complete
            TRAINING_STATE.update({
                "status": "completed",
                "elapsed_time_seconds": time.time() - TRAINING_STATE["start_time"],
                "loss": TRAINING_STATE["loss"]
            })
            logger.info("Fine-tuning completed successfully. Model is ready for production inference!")

        except Exception as e:
            logger.error(f"Training run failed: {str(e)}")
            TRAINING_STATE.update({
                "status": "failed",
                "error": str(e)
            })


def get_training_status() -> Dict[str, Any]:
    """
    Returns global status of active/past training jobs.
    """
    global TRAINING_STATE
    if TRAINING_STATE["status"] == "running":
        TRAINING_STATE["elapsed_time_seconds"] = time.time() - TRAINING_STATE["start_time"]
    return TRAINING_STATE

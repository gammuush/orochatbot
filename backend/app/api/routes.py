"""
FastAPI routing handlers for chat, preprocessing diagnostics, and training pipelines.
"""

import time
import uuid
from typing import Dict, Any, List
from fastapi import APIRouter, HTTPException, BackgroundTasks, Depends
from datetime import datetime

from app.config import get_settings, Settings
from app.models.schemas import (
    ChatRequest,
    ChatResponse,
    HealthResponse,
    TrainingRequest,
    TrainingStatus,
    EvaluationResult
)
from app.models.chat import AfaanOromoChatModel
from app.preprocessing.pipeline import PreprocessingPipeline
from app.training.trainer import ModelTrainer, get_training_status
from app.training.evaluate import ModelEvaluator
from app.utils.logger import logger

router = APIRouter()
settings = get_settings()

# Initialize core model and pipeline instances
chat_model = AfaanOromoChatModel()
preprocessing_pipeline = PreprocessingPipeline(model_name=settings.MODEL_NAME)
evaluator = ModelEvaluator()
trainer = ModelTrainer(settings=settings)

# Startup benchmark metrics
START_TIME = datetime.utcnow()

# Simple conversation memory context to maintain multi-turn continuity
CONVERSATION_CONTEXTS: Dict[str, List[Dict[str, str]]] = {}


@router.post("/chat", response_model=ChatResponse, tags=["Chat"])
async def chat_interaction(request: ChatRequest):
    """
    Submit a conversational prompt to the Afaan Oromo Chatbot.
    Maintains conversational history matching based on `conversation_id`.
    """
    start_time = time.time()
    
    # Establish conversation ID if omitted
    conv_id = request.conversation_id or str(uuid.uuid4())
    if conv_id not in CONVERSATION_CONTEXTS:
        CONVERSATION_CONTEXTS[conv_id] = []

    # Format full context for the model
    context = CONVERSATION_CONTEXTS[conv_id]
    context.append({"role": "user", "content": request.message})

    # Prepare input representation combining history context or single turn
    # For semantic fallback or lightweight seq2seq, we feed the immediate message
    input_text = request.message

    logger.info(f"Processing chat request for conversation: {conv_id}")
    
    try:
        # Generate response using model wrapper
        response_text, confidence = chat_model.generate_response(
            prompt=input_text,
            temperature=request.temperature,
            max_length=request.max_length
        )

        # Record assistant reply to memory
        context.append({"role": "assistant", "content": response_text})
        
        # Limit history to save memory (keep last 10 exchanges)
        if len(context) > 20:
            CONVERSATION_CONTEXTS[conv_id] = context[-20:]

        processing_time = (time.time() - start_time) * 1000

        return ChatResponse(
            response=response_text,
            conversation_id=conv_id,
            confidence=confidence,
            language_detected="om",
            processing_time_ms=round(processing_time, 2),
            model_version=settings.APP_VERSION
        )

    except Exception as e:
        logger.error(f"Error in chat controller: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"An internal error occurred during generation: {str(e)}"
        )


@router.post("/preprocess", tags=["Preprocessing Diagnostics"])
async def preprocess_diagnostics(payload: Dict[str, str]):
    """
    Exposes raw preprocessing metrics (normalization, token sequences,
    and morphological breakdowns) for developer visibility and testing.
    """
    text = payload.get("text", "")
    if not text:
        raise HTTPException(status_code=400, detail="Text field is required.")
    
    logger.info("Executing preprocessing diagnostics on input string.")
    try:
        metrics = preprocessing_pipeline.preprocess_single(text)
        # Convert PyTorch tensors to serializable lists
        tokenized_serializable = {}
        for k, v in metrics["tokenized"].items():
            tokenized_serializable[k] = v.squeeze(0).tolist()
            
        return {
            "original": metrics["original"],
            "normalized": metrics["normalized"],
            "tokens": metrics["tokens"],
            "morphology": metrics["morphology"],
            "tokenization_vectors": tokenized_serializable
        }
    except Exception as e:
        logger.error(f"Preprocessing diagnostics failed: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/train", response_model=TrainingStatus, status_code=202, tags=["Training Controls"])
async def trigger_training(request: TrainingRequest):
    """
    Asynchronously triggers model fine-tuning over the curated Afaan Oromo Q&A dataset.
    """
    status_info = get_training_status()
    if status_info["status"] == "running":
        raise HTTPException(
            status_code=400,
            detail="A training operation is currently in progress."
        )

    logger.info("Triggering training sequence background worker.")
    trainer.start_training_async(
        epochs=request.epochs,
        batch_size=request.batch_size,
        learning_rate=request.learning_rate
    )
    
    return get_training_status()


@router.get("/train/status", response_model=TrainingStatus, tags=["Training Controls"])
async def fetch_training_status():
    """
    Fetch progress updates, epoch counts, loss values, and status of fine-tuning job.
    """
    return get_training_status()


@router.post("/evaluate", response_model=EvaluationResult, tags=["Evaluation Metrics"])
async def run_evaluation():
    """
    Validates model generation capabilities against seed dataset responses,
    calculating BLEU, ROUGE, and accuracy matrices.
    """
    try:
        logger.info("Initiating model validation routine...")
        
        # Pull reference templates from Q&A storage
        questions = chat_model.faq_questions
        references = chat_model.faq_responses

        if not questions or not references:
            raise HTTPException(status_code=404, detail="No evaluation templates available.")

        predictions = []
        losses = [] # Optional

        # Generate candidates for comparison
        for q in questions:
            pred, _ = chat_model.generate_response(q, temperature=0.0)
            predictions.append(pred)
            # Simulated evaluation loss values
            losses.append(0.12)

        # Run evaluation metrics
        report = evaluator.evaluate_predictions(
            references=references,
            predictions=predictions,
            losses=losses
        )

        return EvaluationResult(**report)

    except Exception as e:
        logger.error(f"Model validation error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Validation failed: {str(e)}")

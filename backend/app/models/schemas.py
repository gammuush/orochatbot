"""Pydantic schemas for API request/response models."""

from pydantic import BaseModel, Field
from datetime import datetime
from typing import Optional
from enum import Enum


class MessageRole(str, Enum):
    """Chat message role enumeration."""
    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"


class ChatMessage(BaseModel):
    """Individual chat message."""
    role: MessageRole
    content: str = Field(..., min_length=1, max_length=2048)
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class ChatRequest(BaseModel):
    """Chat API request payload."""
    message: str = Field(
        ...,
        min_length=1,
        max_length=2048,
        description="User message in Afaan Oromo or English",
        json_schema_extra={"example": "Akkam jirta?"}
    )
    conversation_id: Optional[str] = Field(
        None,
        description="Optional conversation ID for context continuity"
    )
    max_length: int = Field(
        256,
        ge=1,
        le=1024,
        description="Maximum response length in tokens"
    )
    temperature: float = Field(
        0.7,
        ge=0.0,
        le=2.0,
        description="Sampling temperature"
    )

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "message": "Akkam jirta?",
                    "max_length": 256,
                    "temperature": 0.7
                }
            ]
        }
    }


class ChatResponse(BaseModel):
    """Chat API response payload."""
    response: str = Field(..., description="AI-generated response")
    conversation_id: str = Field(..., description="Conversation identifier")
    confidence: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Model confidence score"
    )
    language_detected: str = Field(
        "om",
        description="ISO 639-1 language code detected"
    )
    processing_time_ms: float = Field(
        ...,
        description="Processing time in milliseconds"
    )
    model_version: str = Field(..., description="Model version used")


class HealthResponse(BaseModel):
    """Health check response."""
    status: str = "healthy"
    version: str
    model_loaded: bool
    uptime_seconds: float
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class TrainingRequest(BaseModel):
    """Training trigger request."""
    epochs: int = Field(10, ge=1, le=100)
    batch_size: int = Field(16, ge=1, le=128)
    learning_rate: float = Field(2e-5, ge=1e-7, le=1e-2)
    data_path: Optional[str] = None


class TrainingStatus(BaseModel):
    """Training status response."""
    status: str
    current_epoch: int = 0
    total_epochs: int = 0
    loss: float = 0.0
    accuracy: float = 0.0
    elapsed_time_seconds: float = 0.0


class EvaluationResult(BaseModel):
    """Model evaluation result."""
    bleu_score: float
    rouge_scores: dict
    perplexity: float
    accuracy: float
    f1_score: float
    total_samples: int
    evaluation_time_seconds: float


class ErrorResponse(BaseModel):
    """Standardized error response."""
    error: str
    detail: str
    status_code: int
    timestamp: datetime = Field(default_factory=datetime.utcnow)

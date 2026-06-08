"""Application configuration settings."""

import os
from pathlib import Path
from pydantic_settings import BaseSettings
from functools import lru_cache


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    # Application
    APP_NAME: str = "Afaan Oromo AI Chatbot"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = False
    HOST: str = "0.0.0.0"
    PORT: int = 8000

    # CORS
    CORS_ORIGINS: list[str] = ["http://localhost:3000", "http://localhost:5173"]

    # Model
    MODEL_NAME: str = "xlm-roberta-base"
    MODEL_PATH: str = str(Path(__file__).parent.parent / "data" / "models" / "chatbot")
    MAX_INPUT_LENGTH: int = 512
    MAX_OUTPUT_LENGTH: int = 256
    TEMPERATURE: float = 0.7
    TOP_P: float = 0.9
    TOP_K: int = 50

    # Training
    TRAINING_DATA_PATH: str = str(Path(__file__).parent.parent / "data" / "raw" / "conversations.json")
    PROCESSED_DATA_PATH: str = str(Path(__file__).parent.parent / "data" / "processed")
    BATCH_SIZE: int = 16
    LEARNING_RATE: float = 2e-5
    NUM_EPOCHS: int = 10
    WARMUP_STEPS: int = 500
    WEIGHT_DECAY: float = 0.01

    # Logging
    LOG_LEVEL: str = "INFO"
    LOG_FILE: str = "app.log"

    # Rate Limiting
    RATE_LIMIT_REQUESTS: int = 60
    RATE_LIMIT_WINDOW: int = 60  # seconds

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


@lru_cache()
def get_settings() -> Settings:
    """Get cached application settings."""
    return Settings()

"""
Afaan Oromo AI Chatbot - Main FastAPI Entrypoint
"""

import time
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse, JSONResponse
from datetime import datetime

from app.config import get_settings
from app.api.routes import router as api_router
from app.api.middleware import RateLimitMiddleware
from app.utils.logger import logger
from app.models.schemas import HealthResponse

# Initialize configuration settings
settings = get_settings()

app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description="Production-grade conversational chatbot framework for the Afaan Oromo language, built on top of XLM-RoBERTa representations, fine-tuning sequences, and FastAPI.",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Enable CORS (Cross-Origin Resource Sharing)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Apply Rate Limiting Security Middleware
app.add_middleware(RateLimitMiddleware)

# Track uptime start
START_TIME = time.time()


@app.middleware("http")
async def add_process_time_header(request: Request, call_next):
    """
    Log performance process times and inject timing headers.
    """
    start_time = time.time()
    response = await call_next(request)
    process_time = time.time() - start_time
    response.headers["X-Process-Time"] = f"{process_time:.4f}s"
    
    # Exclude basic logs for high-frequency health probes
    if request.url.path != "/health":
        logger.info(
            f"Method: {request.method} | Path: {request.url.path} | "
            f"Status: {response.status_code} | Process Time: {process_time:.4f}s"
        )
    return response


# Mount standard routing modules
app.include_router(api_router, prefix="/api")


@app.get("/", include_in_schema=False)
async def root_redirect():
    """
    Redirect the root access to interactive API documentation.
    """
    return RedirectResponse(url="/docs")


@app.get("/health", response_model=HealthResponse, tags=["System Health"])
async def health_check():
    """
    Retrieves health diagnostics and operational status.
    """
    # Verify if model fallback / primary components are online
    # If faq_questions exist, the pipeline fallback is loaded.
    from app.api.routes import chat_model
    model_loaded = chat_model.faq_embeddings is not None or chat_model.model is not None
    
    uptime = time.time() - START_TIME
    
    return HealthResponse(
        status="healthy",
        version=settings.APP_VERSION,
        model_loaded=model_loaded,
        uptime_seconds=round(uptime, 2)
    )


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """
    Intercepts unhandled exceptions globally and serializes standard JSON replies.
    """
    logger.critical(f"Global exception intercepted: {str(exc)}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={
            "error": "Internal Server Error",
            "detail": "An unexpected error occurred. Please contact the administrator or check server logs.",
            "status_code": 500,
            "timestamp": datetime.utcnow().isoformat()
        }
    )


if __name__ == "__main__":
    import uvicorn
    logger.info(f"Launching {settings.APP_NAME} in standalone mode...")
    uvicorn.run(
        "main:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=settings.DEBUG
    )

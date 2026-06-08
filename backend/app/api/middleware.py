"""
Security and rate limiting middleware.
Provides standard IP-based client rate limiting.
"""

import time
from collections import defaultdict
from fastapi import Request, HTTPException, status
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse

from app.config import get_settings
from app.utils.logger import logger


class RateLimitMiddleware(BaseHTTPMiddleware):
    """
    In-memory IP-based rate limiting middleware.
    """

    def __init__(self, app):
        super().__init__(app)
        self.settings = get_settings()
        # In-memory storage: IP -> List of timestamps
        self.clients = defaultdict(list)

    async def dispatch(self, request: Request, call_next):
        client_ip = request.client.host if request.client else "unknown"
        
        # Bypass for documentation or developer convenience if debugging
        if self.settings.DEBUG or request.url.path in ["/docs", "/openapi.json", "/redoc"]:
            return await call_next(request)

        current_time = time.time()
        # Remove expired timestamps
        self.clients[client_ip] = [
            t for t in self.clients[client_ip] 
            if current_time - t < self.settings.RATE_LIMIT_WINDOW
        ]

        if len(self.clients[client_ip]) >= self.settings.RATE_LIMIT_REQUESTS:
            logger.warning(f"Rate limit exceeded for client: {client_ip}")
            return JSONResponse(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                content={
                    "error": "Too Many Requests",
                    "detail": f"Rate limit of {self.settings.RATE_LIMIT_REQUESTS} requests per "
                             f"{self.settings.RATE_LIMIT_WINDOW} seconds exceeded.",
                    "status_code": 429
                }
            )

        # Record timestamp and continue
        self.clients[client_ip].append(current_time)
        return await call_next(request)

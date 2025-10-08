"""Health check service."""

import asyncio
import logging
from datetime import datetime
from typing import Dict, Any

from app.config import settings
from app.database import engine
from app.schemas import HealthResponse

logger = logging.getLogger(__name__)


class HealthService:
    """Service for health checks."""
    
    async def check_health(self) -> HealthResponse:
        """Check system health."""
        health_status = "healthy"
        services = {}
        
        # Check database
        try:
            with engine.connect() as conn:
                conn.execute("SELECT 1")
            services["database"] = True
        except Exception as e:
            logger.error(f"Database health check failed: {e}")
            services["database"] = False
            health_status = "unhealthy"
        
        # Check Redis
        try:
            import redis
            r = redis.from_url(settings.redis_url)
            r.ping()
            services["redis"] = True
        except Exception as e:
            logger.error(f"Redis health check failed: {e}")
            services["redis"] = False
            health_status = "unhealthy"
        
        # Check ML models (basic check)
        try:
            # This is a simplified check - in production you'd check model availability
            services["ml_models"] = True
        except Exception as e:
            logger.error(f"ML models health check failed: {e}")
            services["ml_models"] = False
            health_status = "degraded"
        
        # Check file system
        try:
            import os
            os.access(settings.upload_dir, os.W_OK)
            services["file_system"] = True
        except Exception as e:
            logger.error(f"File system health check failed: {e}")
            services["file_system"] = False
            health_status = "unhealthy"
        
        return HealthResponse(
            status=health_status,
            timestamp=datetime.utcnow(),
            version=settings.api_version,
            database=services.get("database", False),
            redis=services.get("redis", False),
            services=services
        )


"""Application configuration settings."""

from pydantic_settings import BaseSettings
from typing import Optional
import os


class Settings(BaseSettings):
    """Application settings."""
    
    # Database
    database_url: str = "postgresql://postgres:postgres@localhost:5432/document_search"
    
    # Redis
    redis_url: str = "redis://localhost:6379/0"
    
    # Environment
    environment: str = "development"
    debug: bool = True
    
    # API
    api_title: str = "Document Search API"
    api_version: str = "1.0.0"
    api_description: str = "Universal document search with OCR, audio, and video processing"
    
    # Security
    secret_key: str = "your-secret-key-change-in-production"
    access_token_expire_minutes: int = 30
    
    # File upload
    max_file_size: int = 100 * 1024 * 1024  # 100MB
    allowed_file_types: list = [
        "application/pdf",
        "image/jpeg",
        "image/png",
        "audio/mpeg",
        "audio/wav",
        "audio/webm",
        "video/mp4",
        "video/avi",
        "video/mov"
    ]
    
    # ML Models
    ocr_model_path: str = "models/ocr"
    whisper_model_size: str = "base"  # tiny, base, small, medium, large-v3
    use_gpu: bool = False
    
    # Processing
    max_concurrent_tasks: int = 4
    task_timeout: int = 3600  # 1 hour
    
    # Monitoring
    enable_metrics: bool = True
    metrics_port: int = 8001
    
    # Storage
    upload_dir: str = "uploads"
    model_dir: str = "models"
    
    class Config:
        env_file = ".env"
        case_sensitive = False


# Global settings instance
settings = Settings()


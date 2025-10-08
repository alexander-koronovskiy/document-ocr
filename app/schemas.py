"""Pydantic schemas for API request/response models."""

from pydantic import BaseModel, Field, validator
from typing import Optional, List, Dict, Any, Union
from datetime import datetime
from enum import Enum


class ContentType(str, Enum):
    """Content type enumeration."""
    DOCUMENT = "document"
    AUDIO = "audio"
    VIDEO = "video"
    TELEGRAM = "telegram"


class ProcessingStatus(str, Enum):
    """Processing status enumeration."""
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class TaskStatus(str, Enum):
    """Task status enumeration."""
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


# Base schemas
class DocumentBase(BaseModel):
    """Base document schema."""
    title: str = Field(..., max_length=500)
    author: Optional[str] = Field(None, max_length=255)
    tags: Optional[Dict[str, Any]] = None
    lang: str = Field("ru", max_length=10)
    content_type: ContentType
    source_path: Optional[str] = None


class DocumentCreate(DocumentBase):
    """Document creation schema."""
    pass


class DocumentUpdate(BaseModel):
    """Document update schema."""
    title: Optional[str] = Field(None, max_length=500)
    author: Optional[str] = Field(None, max_length=255)
    tags: Optional[Dict[str, Any]] = None
    lang: Optional[str] = Field(None, max_length=10)


class DocumentResponse(DocumentBase):
    """Document response schema."""
    doc_id: str
    created_at: datetime
    updated_at: Optional[datetime] = None
    file_size: Optional[int] = None
    processing_status: ProcessingStatus
    error_message: Optional[str] = None
    
    class Config:
        from_attributes = True


# Search schemas
class SearchRequest(BaseModel):
    """Search request schema."""
    query: str = Field(..., min_length=1, max_length=1000)
    content_type: Optional[ContentType] = None
    author: Optional[str] = None
    tags: Optional[List[str]] = None
    date_from: Optional[datetime] = None
    date_to: Optional[datetime] = None
    limit: int = Field(20, ge=1, le=100)
    offset: int = Field(0, ge=0)
    highlight: bool = True


class SearchResult(BaseModel):
    """Search result schema."""
    doc_id: str
    title: str
    author: Optional[str]
    content_type: ContentType
    created_at: datetime
    relevance_score: float
    highlighted_text: Optional[str] = None
    source_info: Optional[Dict[str, Any]] = None  # Page number, time segment, etc.


class SearchResponse(BaseModel):
    """Search response schema."""
    results: List[SearchResult]
    total: int
    query: str
    processing_time: float


# Task schemas
class TaskResponse(BaseModel):
    """Task response schema."""
    task_id: str
    doc_id: str
    task_type: str
    status: TaskStatus
    created_at: datetime
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    progress: int = Field(0, ge=0, le=100)
    error_message: Optional[str] = None
    task_metadata: Optional[Dict[str, Any]] = None
    
    class Config:
        from_attributes = True


# File upload schemas
class FileUploadResponse(BaseModel):
    """File upload response schema."""
    doc_id: str
    filename: str
    content_type: ContentType
    file_size: int
    task_id: str
    message: str


# Health check schema
class HealthResponse(BaseModel):
    """Health check response schema."""
    status: str
    timestamp: datetime
    version: str
    database: bool
    redis: bool
    services: Dict[str, bool]


# Error schemas
class ErrorResponse(BaseModel):
    """Error response schema."""
    error: str
    detail: Optional[str] = None
    timestamp: datetime


# Statistics schemas
class StatisticsResponse(BaseModel):
    """Statistics response schema."""
    total_documents: int
    documents_by_type: Dict[str, int]
    total_pages: int
    total_audio_segments: int
    total_video_segments: int
    processing_tasks: Dict[str, int]
    last_updated: datetime


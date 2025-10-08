"""Database models for document search system."""

from sqlalchemy import Column, Integer, String, Text, DateTime, Boolean, Float, JSON, ForeignKey, Index
from sqlalchemy.dialects.postgresql import TSVECTOR
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func
from app.database import Base


class Document(Base):
    """Document metadata table."""
    __tablename__ = "documents"
    
    doc_id = Column(String(255), primary_key=True)
    title = Column(String(500), nullable=False)
    author = Column(String(255))
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), onupdate=func.now())
    tags = Column(JSON)
    lang = Column(String(10), default="ru")
    content_type = Column(String(50), nullable=False)  # document, audio, video, telegram
    source_path = Column(String(1000))
    file_size = Column(Integer)
    processing_status = Column(String(50), default="pending")  # pending, processing, completed, failed
    error_message = Column(Text)
    
    # Relationships
    pages = relationship("Page", back_populates="document", cascade="all, delete-orphan")
    audio_segments = relationship("AudioSegment", back_populates="document", cascade="all, delete-orphan")
    video_segments = relationship("VideoSegment", back_populates="document", cascade="all, delete-orphan")


class Page(Base):
    """Document pages table for OCR results."""
    __tablename__ = "pages"
    
    page_id = Column(Integer, primary_key=True, autoincrement=True)
    doc_id = Column(String(255), ForeignKey("documents.doc_id"), nullable=False)
    page_no = Column(Integer, nullable=False)
    text = Column(Text)
    tsv = Column(TSVECTOR)  # Full-text search vector
    ocr_meta = Column(JSON)  # OCR metadata (confidence, coordinates, etc.)
    content_type = Column(String(50), default="document")
    processing_time = Column(Float)  # Processing time in seconds
    
    # Relationships
    document = relationship("Document", back_populates="pages")
    
    # Indexes
    __table_args__ = (
        Index('idx_pages_tsv', 'tsv', postgresql_using='gin'),
        Index('idx_pages_doc_id', 'doc_id'),
    )


class AudioSegment(Base):
    """Audio segments table for transcription results."""
    __tablename__ = "audio_segments"
    
    segment_id = Column(Integer, primary_key=True, autoincrement=True)
    doc_id = Column(String(255), ForeignKey("documents.doc_id"), nullable=False)
    start_time = Column(Float, nullable=False)  # Start time in seconds
    end_time = Column(Float, nullable=False)    # End time in seconds
    text = Column(Text)
    tsv = Column(TSVECTOR)  # Full-text search vector
    confidence = Column(Float)  # Transcription confidence
    processing_time = Column(Float)  # Processing time in seconds
    
    # Relationships
    document = relationship("Document", back_populates="audio_segments")
    
    # Indexes
    __table_args__ = (
        Index('idx_audio_tsv', 'tsv', postgresql_using='gin'),
        Index('idx_audio_doc_id', 'doc_id'),
    )


class VideoSegment(Base):
    """Video segments table for transcription and analysis results."""
    __tablename__ = "video_segments"
    
    segment_id = Column(Integer, primary_key=True, autoincrement=True)
    doc_id = Column(String(255), ForeignKey("documents.doc_id"), nullable=False)
    start_time = Column(Float, nullable=False)  # Start time in seconds
    end_time = Column(Float, nullable=False)    # End time in seconds
    text = Column(Text)
    tsv = Column(TSVECTOR)  # Full-text search vector
    is_question = Column(Boolean, default=False)  # Is this segment a question/task?
    confidence = Column(Float)  # Transcription confidence
    processing_time = Column(Float)  # Processing time in seconds
    
    # Relationships
    document = relationship("Document", back_populates="video_segments")
    
    # Indexes
    __table_args__ = (
        Index('idx_video_tsv', 'tsv', postgresql_using='gin'),
        Index('idx_video_doc_id', 'doc_id'),
        Index('idx_video_questions', 'is_question'),
    )


class ProcessingTask(Base):
    """Processing tasks table for tracking Celery tasks."""
    __tablename__ = "processing_tasks"
    
    task_id = Column(String(255), primary_key=True)
    doc_id = Column(String(255), ForeignKey("documents.doc_id"), nullable=False)
    task_type = Column(String(50), nullable=False)  # ocr, transcribe, analyze
    status = Column(String(50), default="pending")  # pending, running, completed, failed
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    started_at = Column(DateTime(timezone=True))
    completed_at = Column(DateTime(timezone=True))
    error_message = Column(Text)
    progress = Column(Integer, default=0)  # Progress percentage
    task_metadata = Column(JSON)  # Additional task metadata
    
    # Relationships
    document = relationship("Document")
    
    # Indexes
    __table_args__ = (
        Index('idx_tasks_status', 'status'),
        Index('idx_tasks_doc_id', 'doc_id'),
    )


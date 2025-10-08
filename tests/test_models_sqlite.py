"""Test models for SQLite compatibility."""

from sqlalchemy import Column, Integer, String, Text, Float, DateTime, Boolean, JSON, ForeignKey
from sqlalchemy.orm import relationship
from datetime import datetime
from app.database import Base


class TestDocument(Base):
    """Test document model without TSVECTOR."""
    __tablename__ = "test_documents"
    
    doc_id = Column(String(255), primary_key=True)
    title = Column(String(500), nullable=False)
    author = Column(String(255))
    content_type = Column(String(50), nullable=False, default="document")
    processing_status = Column(String(50), nullable=False, default="pending")
    tags = Column(JSON)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    pages = relationship("TestPage", back_populates="document", cascade="all, delete-orphan")
    audio_segments = relationship("TestAudioSegment", back_populates="document", cascade="all, delete-orphan")
    video_segments = relationship("TestVideoSegment", back_populates="document", cascade="all, delete-orphan")
    processing_tasks = relationship("TestProcessingTask", back_populates="document", cascade="all, delete-orphan")


class TestPage(Base):
    """Test page model without TSVECTOR."""
    __tablename__ = "test_pages"
    
    page_id = Column(Integer, primary_key=True, autoincrement=True)
    doc_id = Column(String(255), ForeignKey("test_documents.doc_id"), nullable=False)
    page_number = Column(Integer, nullable=False)
    content = Column(Text)
    confidence_score = Column(Float)
    processing_time = Column(Float)
    
    # Relationships
    document = relationship("TestDocument", back_populates="pages")


class TestAudioSegment(Base):
    """Test audio segment model without TSVECTOR."""
    __tablename__ = "test_audio_segments"
    
    segment_id = Column(Integer, primary_key=True, autoincrement=True)
    doc_id = Column(String(255), ForeignKey("test_documents.doc_id"), nullable=False)
    start_time = Column(Float, nullable=False)
    end_time = Column(Float, nullable=False)
    text = Column(Text)
    confidence_score = Column(Float)
    speaker_id = Column(String(100))
    processing_time = Column(Float)
    
    # Relationships
    document = relationship("TestDocument", back_populates="audio_segments")


class TestVideoSegment(Base):
    """Test video segment model without TSVECTOR."""
    __tablename__ = "test_video_segments"
    
    segment_id = Column(Integer, primary_key=True, autoincrement=True)
    doc_id = Column(String(255), ForeignKey("test_documents.doc_id"), nullable=False)
    start_time = Column(Float, nullable=False)
    end_time = Column(Float, nullable=False)
    text = Column(Text)
    confidence_score = Column(Float)
    speaker_id = Column(String(100))
    is_question = Column(Boolean, default=False)
    processing_time = Column(Float)
    
    # Relationships
    document = relationship("TestDocument", back_populates="video_segments")


class TestProcessingTask(Base):
    """Test processing task model."""
    __tablename__ = "test_processing_tasks"
    
    task_id = Column(String(255), primary_key=True)
    doc_id = Column(String(255), ForeignKey("test_documents.doc_id"), nullable=False)
    task_type = Column(String(50), nullable=False)
    status = Column(String(50), nullable=False, default="pending")
    progress = Column(Integer, default=0)
    task_metadata = Column(JSON)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    document = relationship("TestDocument", back_populates="processing_tasks")

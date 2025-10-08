"""Tests for database models."""

import pytest
from datetime import datetime
from sqlalchemy.orm import Session

from app.models import Document, Page, AudioSegment, VideoSegment, ProcessingTask
from app.schemas import ContentType


class TestDocument:
    """Test Document model."""
    
    def test_create_document(self, db_session: Session):
        """Test creating a document."""
        document = Document(
            doc_id="test-doc-1",
            title="Test Document",
            author="Test Author",
            content_type=ContentType.DOCUMENT.value,
            source_path="/test/path/document.pdf",
            file_size=1024,
            processing_status="pending"
        )
        
        db_session.add(document)
        db_session.commit()
        db_session.refresh(document)
        
        assert document.doc_id == "test-doc-1"
        assert document.title == "Test Document"
        assert document.author == "Test Author"
        assert document.content_type == ContentType.DOCUMENT.value
        assert document.processing_status == "pending"
        assert document.created_at is not None
    
    def test_document_relationships(self, db_session: Session, sample_document: Document):
        """Test document relationships."""
        # Create related pages
        page1 = Page(
            doc_id=sample_document.doc_id,
            page_no=1,
            text="Page 1 content",
            tsv="page content",
            content_type="document"
        )
        page2 = Page(
            doc_id=sample_document.doc_id,
            page_no=2,
            text="Page 2 content",
            tsv="page content",
            content_type="document"
        )
        
        db_session.add_all([page1, page2])
        db_session.commit()
        
        # Test relationships
        assert len(sample_document.pages) == 2
        assert sample_document.pages[0].page_no == 1
        assert sample_document.pages[1].page_no == 2


class TestPage:
    """Test Page model."""
    
    def test_create_page(self, db_session: Session, sample_document: Document):
        """Test creating a page."""
        page = Page(
            doc_id=sample_document.doc_id,
            page_no=1,
            text="Test page content",
            tsv="test page content",
            content_type="document",
            processing_time=1.5
        )
        
        db_session.add(page)
        db_session.commit()
        db_session.refresh(page)
        
        assert page.page_no == 1
        assert page.text == "Test page content"
        assert page.tsv == "test page content"
        assert page.processing_time == 1.5
        assert page.document.doc_id == sample_document.doc_id
    
    def test_page_metadata(self, db_session: Session, sample_document: Document):
        """Test page metadata storage."""
        metadata = {
            "confidence": 0.95,
            "coordinates": [[0, 0, 100, 20]],
            "text_lines_count": 1
        }
        
        page = Page(
            doc_id=sample_document.doc_id,
            page_no=1,
            text="Test content",
            tsv="test content",
            ocr_meta=metadata,
            content_type="document"
        )
        
        db_session.add(page)
        db_session.commit()
        db_session.refresh(page)
        
        assert page.ocr_meta["confidence"] == 0.95
        assert page.ocr_meta["text_lines_count"] == 1


class TestAudioSegment:
    """Test AudioSegment model."""
    
    def test_create_audio_segment(self, db_session: Session, sample_document: Document):
        """Test creating an audio segment."""
        segment = AudioSegment(
            doc_id=sample_document.doc_id,
            start_time=0.0,
            end_time=10.0,
            text="Test audio transcription",
            tsv="test audio transcription",
            confidence=0.95,
            processing_time=2.0
        )
        
        db_session.add(segment)
        db_session.commit()
        db_session.refresh(segment)
        
        assert segment.start_time == 0.0
        assert segment.end_time == 10.0
        assert segment.text == "Test audio transcription"
        assert segment.confidence == 0.95
        assert segment.document.doc_id == sample_document.doc_id
    
    def test_audio_segment_duration(self, db_session: Session, sample_document: Document):
        """Test audio segment duration calculation."""
        segment = AudioSegment(
            doc_id=sample_document.doc_id,
            start_time=5.0,
            end_time=15.0,
            text="Test",
            tsv="test"
        )
        
        db_session.add(segment)
        db_session.commit()
        
        # Duration should be 10 seconds
        assert segment.end_time - segment.start_time == 10.0


class TestVideoSegment:
    """Test VideoSegment model."""
    
    def test_create_video_segment(self, db_session: Session, sample_document: Document):
        """Test creating a video segment."""
        segment = VideoSegment(
            doc_id=sample_document.doc_id,
            start_time=0.0,
            end_time=15.0,
            text="Test video transcription",
            tsv="test video transcription",
            is_question=True,
            confidence=0.90,
            processing_time=3.0
        )
        
        db_session.add(segment)
        db_session.commit()
        db_session.refresh(segment)
        
        assert segment.start_time == 0.0
        assert segment.end_time == 15.0
        assert segment.is_question is True
        assert segment.confidence == 0.90
        assert segment.document.doc_id == sample_document.doc_id
    
    def test_video_segment_question_detection(self, db_session: Session, sample_document: Document):
        """Test video segment question detection."""
        # Question segment
        question_segment = VideoSegment(
            doc_id=sample_document.doc_id,
            start_time=0.0,
            end_time=5.0,
            text="What is the main topic?",
            tsv="what main topic",
            is_question=True
        )
        
        # Non-question segment
        regular_segment = VideoSegment(
            doc_id=sample_document.doc_id,
            start_time=5.0,
            end_time=10.0,
            text="This is a statement.",
            tsv="statement",
            is_question=False
        )
        
        db_session.add_all([question_segment, regular_segment])
        db_session.commit()
        
        assert question_segment.is_question is True
        assert regular_segment.is_question is False


class TestProcessingTask:
    """Test ProcessingTask model."""
    
    def test_create_processing_task(self, db_session: Session, sample_document: Document):
        """Test creating a processing task."""
        task = ProcessingTask(
            task_id="test-task-1",
            doc_id=sample_document.doc_id,
            task_type="ocr",
            status="pending",
            progress=0,
            metadata={"filename": "test.pdf"}
        )
        
        db_session.add(task)
        db_session.commit()
        db_session.refresh(task)
        
        assert task.task_id == "test-task-1"
        assert task.doc_id == sample_document.doc_id
        assert task.task_type == "ocr"
        assert task.status == "pending"
        assert task.progress == 0
        assert task.metadata["filename"] == "test.pdf"
    
    def test_task_status_transitions(self, db_session: Session, sample_document: Document):
        """Test task status transitions."""
        task = ProcessingTask(
            task_id="test-task-1",
            doc_id=sample_document.doc_id,
            task_type="ocr",
            status="pending"
        )
        
        db_session.add(task)
        db_session.commit()
        
        # Test status updates
        task.status = "running"
        task.started_at = datetime.utcnow()
        db_session.commit()
        
        assert task.status == "running"
        assert task.started_at is not None
        
        task.status = "completed"
        task.completed_at = datetime.utcnow()
        task.progress = 100
        db_session.commit()
        
        assert task.status == "completed"
        assert task.completed_at is not None
        assert task.progress == 100
    
    def test_task_metadata(self, db_session: Session, sample_document: Document):
        """Test task metadata storage."""
        metadata = {
            "filename": "test.pdf",
            "file_size": 1024,
            "processing_options": {
                "language": "ru",
                "model": "base"
            }
        }
        
        task = ProcessingTask(
            task_id="test-task-1",
            doc_id=sample_document.doc_id,
            task_type="ocr",
            status="pending",
            metadata=metadata
        )
        
        db_session.add(task)
        db_session.commit()
        db_session.refresh(task)
        
        assert task.metadata["filename"] == "test.pdf"
        assert task.metadata["file_size"] == 1024
        assert task.metadata["processing_options"]["language"] == "ru"


class TestModelConstraints:
    """Test model constraints and validations."""
    
    def test_document_required_fields(self, db_session: Session):
        """Test document required fields."""
        # Test missing required fields
        with pytest.raises(Exception):  # SQLAlchemy will raise an exception
            document = Document()
            db_session.add(document)
            db_session.commit()
    
    def test_page_foreign_key(self, db_session: Session):
        """Test page foreign key constraint."""
        # Test with non-existent doc_id
        with pytest.raises(Exception):
            page = Page(
                doc_id="non-existent-doc",
                page_no=1,
                text="Test",
                tsv="test"
            )
            db_session.add(page)
            db_session.commit()
    
    def test_unique_constraints(self, db_session: Session):
        """Test unique constraints."""
        # Test unique doc_id
        doc1 = Document(
            doc_id="unique-doc",
            title="Test",
            content_type=ContentType.DOCUMENT.value
        )
        doc2 = Document(
            doc_id="unique-doc",  # Same doc_id
            title="Test 2",
            content_type=ContentType.DOCUMENT.value
        )
        
        db_session.add(doc1)
        db_session.commit()
        
        with pytest.raises(Exception):
            db_session.add(doc2)
            db_session.commit()


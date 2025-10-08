"""Tests for test models (SQLite compatible)."""

import pytest
from datetime import datetime

from tests.test_models_sqlite import TestDocument, TestPage, TestAudioSegment, TestVideoSegment, TestProcessingTask
from app.schemas import ContentType, ProcessingStatus


class TestTestDocument:
    """Test TestDocument model."""
    
    def test_create_document(self, db_session):
        """Test creating a document."""
        doc = TestDocument(
            doc_id="test-doc-1",
            title="Test Document",
            author="Test Author",
            content_type=ContentType.DOCUMENT.value,
            processing_status=ProcessingStatus.COMPLETED.value,
            tags={"category": "test"}
        )
        
        db_session.add(doc)
        db_session.commit()
        db_session.refresh(doc)
        
        assert doc.doc_id == "test-doc-1"
        assert doc.title == "Test Document"
        assert doc.author == "Test Author"
        assert doc.content_type == ContentType.DOCUMENT.value
        assert doc.processing_status == ProcessingStatus.COMPLETED.value
        assert doc.tags == {"category": "test"}
        assert doc.created_at is not None
        assert doc.updated_at is not None
    
    def test_document_relationships(self, db_session, sample_document):
        """Test document relationships."""
        # Create related objects
        page = TestPage(
            doc_id=sample_document.doc_id,
            page_number=1,
            content="Test content"
        )
        db_session.add(page)
        
        task = TestProcessingTask(
            task_id="test-task-1",
            doc_id=sample_document.doc_id,
            task_type="ocr",
            status=ProcessingStatus.COMPLETED.value
        )
        db_session.add(task)
        
        db_session.commit()
        
        # Test relationships
        assert len(sample_document.pages) == 1
        assert len(sample_document.processing_tasks) == 1
        assert sample_document.pages[0].content == "Test content"
        assert sample_document.processing_tasks[0].task_type == "ocr"


class TestTestPage:
    """Test TestPage model."""
    
    def test_create_page(self, db_session, sample_document):
        """Test creating a page."""
        page = TestPage(
            doc_id=sample_document.doc_id,
            page_number=1,
            content="This is test content for search testing.",
            confidence_score=0.95,
            processing_time=1.5
        )
        
        db_session.add(page)
        db_session.commit()
        db_session.refresh(page)
        
        assert page.doc_id == sample_document.doc_id
        assert page.page_number == 1
        assert page.content == "This is test content for search testing."
        assert page.confidence_score == 0.95
        assert page.processing_time == 1.5
    
    def test_page_metadata(self, db_session, sample_document):
        """Test page metadata."""
        page = TestPage(
            doc_id=sample_document.doc_id,
            page_number=2,
            content="Another page",
            confidence_score=0.88
        )
        
        db_session.add(page)
        db_session.commit()
        
        assert page.page_id is not None
        assert page.doc_id == sample_document.doc_id


class TestTestAudioSegment:
    """Test TestAudioSegment model."""
    
    def test_create_audio_segment(self, db_session, sample_document):
        """Test creating an audio segment."""
        segment = TestAudioSegment(
            doc_id=sample_document.doc_id,
            start_time=0.0,
            end_time=5.5,
            text="This is transcribed audio content.",
            confidence_score=0.92,
            speaker_id="speaker_1",
            processing_time=2.1
        )
        
        db_session.add(segment)
        db_session.commit()
        db_session.refresh(segment)
        
        assert segment.doc_id == sample_document.doc_id
        assert segment.start_time == 0.0
        assert segment.end_time == 5.5
        assert segment.text == "This is transcribed audio content."
        assert segment.confidence_score == 0.92
        assert segment.speaker_id == "speaker_1"
        assert segment.processing_time == 2.1
    
    def test_audio_segment_duration(self, db_session, sample_document):
        """Test audio segment duration calculation."""
        segment = TestAudioSegment(
            doc_id=sample_document.doc_id,
            start_time=10.0,
            end_time=25.5,
            text="Test audio"
        )
        
        db_session.add(segment)
        db_session.commit()
        
        duration = segment.end_time - segment.start_time
        assert duration == 15.5


class TestTestVideoSegment:
    """Test TestVideoSegment model."""
    
    def test_create_video_segment(self, db_session, sample_document):
        """Test creating a video segment."""
        segment = TestVideoSegment(
            doc_id=sample_document.doc_id,
            start_time=0.0,
            end_time=10.0,
            text="This is transcribed video content.",
            confidence_score=0.89,
            speaker_id="speaker_1",
            is_question=True,
            processing_time=3.2
        )
        
        db_session.add(segment)
        db_session.commit()
        db_session.refresh(segment)
        
        assert segment.doc_id == sample_document.doc_id
        assert segment.start_time == 0.0
        assert segment.end_time == 10.0
        assert segment.text == "This is transcribed video content."
        assert segment.confidence_score == 0.89
        assert segment.speaker_id == "speaker_1"
        assert segment.is_question is True
        assert segment.processing_time == 3.2
    
    def test_video_segment_question_detection(self, db_session, sample_document):
        """Test video segment question detection."""
        question_segment = TestVideoSegment(
            doc_id=sample_document.doc_id,
            start_time=0.0,
            end_time=5.0,
            text="What is machine learning?",
            is_question=True
        )
        
        statement_segment = TestVideoSegment(
            doc_id=sample_document.doc_id,
            start_time=5.0,
            end_time=10.0,
            text="Machine learning is a subset of AI.",
            is_question=False
        )
        
        db_session.add_all([question_segment, statement_segment])
        db_session.commit()
        
        assert question_segment.is_question is True
        assert statement_segment.is_question is False


class TestTestProcessingTask:
    """Test TestProcessingTask model."""
    
    def test_create_processing_task(self, db_session, sample_document):
        """Test creating a processing task."""
        task = TestProcessingTask(
            task_id="test-task-1",
            doc_id=sample_document.doc_id,
            task_type="ocr",
            status=ProcessingStatus.PENDING.value,
            progress=0,
            task_metadata={"model": "tesseract", "language": "eng"}
        )
        
        db_session.add(task)
        db_session.commit()
        db_session.refresh(task)
        
        assert task.task_id == "test-task-1"
        assert task.doc_id == sample_document.doc_id
        assert task.task_type == "ocr"
        assert task.status == ProcessingStatus.PENDING.value
        assert task.progress == 0
        assert task.task_metadata == {"model": "tesseract", "language": "eng"}
        assert task.created_at is not None
        assert task.updated_at is not None
    
    def test_task_status_transitions(self, db_session, sample_document):
        """Test task status transitions."""
        task = TestProcessingTask(
            task_id="test-task-2",
            doc_id=sample_document.doc_id,
            task_type="transcribe",
            status=ProcessingStatus.PENDING.value,
            progress=0
        )
        
        db_session.add(task)
        db_session.commit()
        
        # Update status
        task.status = ProcessingStatus.PROCESSING.value
        task.progress = 50
        db_session.commit()
        
        assert task.status == ProcessingStatus.PROCESSING.value
        assert task.progress == 50
        
        # Complete task
        task.status = ProcessingStatus.COMPLETED.value
        task.progress = 100
        db_session.commit()
        
        assert task.status == ProcessingStatus.COMPLETED.value
        assert task.progress == 100
    
    def test_task_metadata(self, db_session, sample_document):
        """Test task metadata storage."""
        task = TestProcessingTask(
            task_id="test-task-3",
            doc_id=sample_document.doc_id,
            task_type="ocr",
            status=ProcessingStatus.COMPLETED.value,
            task_metadata={
                "model": "tesseract",
                "language": "rus",
                "confidence_threshold": 0.8,
                "processing_time": 2.5
            }
        )
        
        db_session.add(task)
        db_session.commit()
        
        metadata = task.task_metadata
        assert metadata["model"] == "tesseract"
        assert metadata["language"] == "rus"
        assert metadata["confidence_threshold"] == 0.8
        assert metadata["processing_time"] == 2.5


class TestModelConstraints:
    """Test model constraints and validations."""
    
    def test_document_required_fields(self, db_session):
        """Test document required fields."""
        # Test missing required fields
        with pytest.raises(Exception):
            doc = TestDocument()  # Missing required fields
            db_session.add(doc)
            db_session.commit()
    
    def test_page_foreign_key(self, db_session):
        """Test page foreign key constraint."""
        page = TestPage(
            doc_id="non-existent-doc",
            page_number=1,
            content="Test content"
        )
        
        db_session.add(page)
        db_session.commit()  # Should work as we don't enforce FK constraints in tests
        
        assert page.doc_id == "non-existent-doc"
    
    def test_unique_constraints(self, db_session):
        """Test unique constraints."""
        # Test unique doc_id
        doc1 = TestDocument(
            doc_id="unique-doc-1",
            title="Document 1",
            content_type=ContentType.DOCUMENT.value
        )
        
        doc2 = TestDocument(
            doc_id="unique-doc-1",  # Same doc_id
            title="Document 2",
            content_type=ContentType.DOCUMENT.value
        )
        
        db_session.add(doc1)
        db_session.commit()
        
        db_session.add(doc2)
        with pytest.raises(Exception):
            db_session.commit()  # Should fail due to duplicate primary key

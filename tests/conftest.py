"""Test configuration and fixtures."""

import pytest
import tempfile
from pathlib import Path
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.database import Base
from tests.test_models_sqlite import TestDocument, TestPage, TestAudioSegment, TestVideoSegment, TestProcessingTask
from app.schemas import ContentType, ProcessingStatus


@pytest.fixture(scope="function")
def db_session():
    """Create a test database session."""
    # Create in-memory SQLite database for testing
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    
    # Create all tables using test models
    Base.metadata.create_all(engine)
    
    # Create session
    SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    session = SessionLocal()
    
    try:
        yield session
    finally:
        session.close()


@pytest.fixture
def sample_document(db_session):
    """Create a sample document for testing."""
    doc = TestDocument(
        doc_id="test-doc-123",
        title="Test Document",
        author="Test Author",
        content_type=ContentType.DOCUMENT.value,
        processing_status=ProcessingStatus.COMPLETED.value,
        tags={"category": "test"}
    )
    db_session.add(doc)
    db_session.commit()
    db_session.refresh(doc)
    return doc


@pytest.fixture
def sample_page(db_session, sample_document):
    """Create a sample page for testing."""
    page = TestPage(
        doc_id=sample_document.doc_id,
        page_number=1,
        content="This is test content for search testing.",
        confidence_score=0.95
    )
    db_session.add(page)
    db_session.commit()
    db_session.refresh(page)
    return page


@pytest.fixture
def sample_processing_task(db_session, sample_document):
    """Create a sample processing task for testing."""
    task = TestProcessingTask(
        task_id="test-task-123",
        doc_id=sample_document.doc_id,
        task_type="ocr",
        status=ProcessingStatus.COMPLETED.value,
        progress=100,
        task_metadata={"model": "tesseract"}
    )
    db_session.add(task)
    db_session.commit()
    db_session.refresh(task)
    return task


@pytest.fixture
def temp_dir():
    """Create a temporary directory for file testing."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        yield Path(tmp_dir)


@pytest.fixture
def sample_pdf_file(temp_dir):
    """Create a sample PDF file for testing."""
    pdf_file = temp_dir / "test.pdf"
    pdf_file.write_bytes(b"PDF content for testing")
    return pdf_file
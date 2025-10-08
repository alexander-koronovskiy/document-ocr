"""Tests for service classes."""

import pytest
from unittest.mock import Mock, patch
from sqlalchemy.orm import Session
from datetime import datetime

from app.services.document_service import DocumentService
from app.services.search_service import SearchService
from app.services.file_service import FileService
from app.services.task_service import TaskService
from app.services.health_service import HealthService
from app.schemas import DocumentCreate, DocumentUpdate, SearchRequest, ContentType


class TestDocumentService:
    """Test DocumentService."""
    
    async def test_create_document(self, db_session: Session):
        """Test creating a document."""
        service = DocumentService()
        document_data = DocumentCreate(
            title="Test Document",
            author="Test Author",
            content_type=ContentType.DOCUMENT,
            tags={"category": "test"}
        )
        
        result = await service.create_document(db_session, document_data)
        
        assert result.title == "Test Document"
        assert result.author == "Test Author"
        assert result.content_type == ContentType.DOCUMENT.value
        assert result.tags == {"category": "test"}
        assert result.processing_status == "pending"
    
    async def test_get_document(self, db_session: Session, sample_document: Document):
        """Test getting a document by ID."""
        service = DocumentService()
        
        result = await service.get_document(db_session, sample_document.doc_id)
        
        assert result is not None
        assert result.doc_id == sample_document.doc_id
        assert result.title == sample_document.title
    
    async def test_get_nonexistent_document(self, db_session: Session):
        """Test getting a non-existent document."""
        service = DocumentService()
        
        result = await service.get_document(db_session, "non-existent-id")
        
        assert result is None
    
    async def test_update_document(self, db_session: Session, sample_document: Document):
        """Test updating a document."""
        service = DocumentService()
        update_data = DocumentUpdate(
            title="Updated Title",
            author="Updated Author"
        )
        
        result = await service.update_document(db_session, sample_document.doc_id, update_data)
        
        assert result.title == "Updated Title"
        assert result.author == "Updated Author"
        assert result.updated_at is not None
    
    async def test_delete_document(self, db_session: Session, sample_document: Document):
        """Test deleting a document."""
        service = DocumentService()
        
        result = await service.delete_document(db_session, sample_document.doc_id)
        
        assert result is True
        
        # Verify document is deleted
        deleted_doc = db_session.query(Document).filter(
            Document.doc_id == sample_document.doc_id
        ).first()
        assert deleted_doc is None
    
    async def test_list_documents(self, db_session: Session):
        """Test listing documents."""
        service = DocumentService()
        
        # Create test documents
        doc1 = Document(
            doc_id="doc-1",
            title="Document 1",
            content_type=ContentType.DOCUMENT.value
        )
        doc2 = Document(
            doc_id="doc-2",
            title="Document 2",
            content_type=ContentType.AUDIO.value
        )
        
        db_session.add_all([doc1, doc2])
        db_session.commit()
        
        # Test listing all documents
        results = await service.list_documents(db_session, skip=0, limit=10)
        assert len(results) == 2
        
        # Test filtering by content type
        results = await service.list_documents(
            db_session, skip=0, limit=10, content_type=ContentType.DOCUMENT.value
        )
        assert len(results) == 1
        assert results[0].content_type == ContentType.DOCUMENT.value
    
    async def test_get_statistics(self, db_session: Session):
        """Test getting statistics."""
        service = DocumentService()
        
        # Create test data
        doc1 = Document(
            doc_id="doc-1",
            title="Document 1",
            content_type=ContentType.DOCUMENT.value
        )
        doc2 = Document(
            doc_id="doc-2",
            title="Document 2",
            content_type=ContentType.AUDIO.value
        )
        
        db_session.add_all([doc1, doc2])
        db_session.commit()
        
        stats = await service.get_statistics(db_session)
        
        assert stats.total_documents == 2
        assert stats.documents_by_type[ContentType.DOCUMENT.value] == 1
        assert stats.documents_by_type[ContentType.AUDIO.value] == 1


class TestSearchService:
    """Test SearchService."""
    
    async def test_search_documents(self, db_session: Session, sample_page: Page):
        """Test searching documents."""
        service = SearchService()
        search_request = SearchRequest(
            query="test content",
            limit=10
        )
        
        results, total = await service.search(db_session, search_request)
        
        assert total >= 0
        assert isinstance(results, list)
    
    async def test_search_with_filters(self, db_session: Session, sample_document: Document):
        """Test searching with filters."""
        service = SearchService()
        search_request = SearchRequest(
            query="test",
            content_type=ContentType.DOCUMENT,
            author="Test Author",
            limit=10
        )
        
        results, total = await service.search(db_session, search_request)
        
        assert total >= 0
        assert isinstance(results, list)
    
    async def test_get_suggestions(self, db_session: Session, sample_document: Document):
        """Test getting search suggestions."""
        service = SearchService()
        
        suggestions = await service.get_suggestions(db_session, "test", limit=5)
        
        assert isinstance(suggestions, list)
        assert len(suggestions) <= 5


class TestFileService:
    """Test FileService."""
    
    def test_determine_content_type(self):
        """Test content type determination."""
        service = FileService()
        
        # Test PDF
        content_type = service._determine_content_type("application/pdf", "document.pdf")
        assert content_type == ContentType.DOCUMENT
        
        # Test image
        content_type = service._determine_content_type("image/jpeg", "image.jpg")
        assert content_type == ContentType.DOCUMENT
        
        # Test audio
        content_type = service._determine_content_type("audio/mpeg", "audio.mp3")
        assert content_type == ContentType.AUDIO
        
        # Test video
        content_type = service._determine_content_type("video/mp4", "video.mp4")
        assert content_type == ContentType.VIDEO
    
    def test_get_task_type(self):
        """Test task type determination."""
        service = FileService()
        
        assert service._get_task_type(ContentType.DOCUMENT) == "ocr"
        assert service._get_task_type(ContentType.AUDIO) == "transcribe"
        assert service._get_task_type(ContentType.VIDEO) == "transcribe"
    
    @patch('app.services.file_service.FileService._start_processing_task')
    async def test_upload_file(self, mock_start_task, db_session: Session, sample_pdf_file: Path):
        """Test file upload."""
        service = FileService()
        mock_start_task.return_value = "test-task-id"
        
        # Mock file upload
        from fastapi import UploadFile
        from io import BytesIO
        
        file_content = sample_pdf_file.read_bytes()
        file_obj = UploadFile(
            filename="test.pdf",
            file=BytesIO(file_content),
            size=len(file_content)
        )
        
        result = await service.upload_file(
            db_session, file_obj, "Test Document", "Test Author"
        )
        
        assert result.doc_id is not None
        assert result.filename == "test.pdf"
        assert result.content_type == ContentType.DOCUMENT
        assert result.file_size > 0
        assert result.task_id == "test-task-id"
    
    def test_delete_file(self, temp_dir: Path):
        """Test file deletion."""
        service = FileService()
        
        # Create a test file
        test_file = temp_dir / "test.txt"
        test_file.write_text("test content")
        
        # Test deletion
        result = service.delete_file("test-doc-id")
        assert result is True  # Should return True even if file doesn't exist


class TestTaskService:
    """Test TaskService."""
    
    async def test_get_task(self, db_session: Session, sample_processing_task: ProcessingTask):
        """Test getting a task by ID."""
        service = TaskService()
        
        result = await service.get_task(db_session, sample_processing_task.task_id)
        
        assert result is not None
        assert result.task_id == sample_processing_task.task_id
        assert result.doc_id == sample_processing_task.doc_id
    
    async def test_get_nonexistent_task(self, db_session: Session):
        """Test getting a non-existent task."""
        service = TaskService()
        
        result = await service.get_task(db_session, "non-existent-task")
        
        assert result is None
    
    async def test_list_tasks(self, db_session: Session, sample_processing_task: ProcessingTask):
        """Test listing tasks."""
        service = TaskService()
        
        results = await service.list_tasks(db_session, skip=0, limit=10)
        
        assert len(results) >= 1
        assert any(task.task_id == sample_processing_task.task_id for task in results)
    
    async def test_update_task_status(self, db_session: Session, sample_processing_task: ProcessingTask):
        """Test updating task status."""
        service = TaskService()
        
        result = await service.update_task_status(
            db_session, 
            sample_processing_task.task_id, 
            "running", 
            progress=50
        )
        
        assert result is True
        
        # Verify update
        updated_task = db_session.query(ProcessingTask).filter(
            ProcessingTask.task_id == sample_processing_task.task_id
        ).first()
        assert updated_task.status == "running"
        assert updated_task.progress == 50
    
    async def test_get_tasks_by_document(self, db_session: Session, sample_document: Document):
        """Test getting tasks by document ID."""
        service = TaskService()
        
        # Create tasks for the document
        task1 = ProcessingTask(
            task_id="task-1",
            doc_id=sample_document.doc_id,
            task_type="ocr",
            status="completed"
        )
        task2 = ProcessingTask(
            task_id="task-2",
            doc_id=sample_document.doc_id,
            task_type="transcribe",
            status="pending"
        )
        
        db_session.add_all([task1, task2])
        db_session.commit()
        
        results = await service.get_tasks_by_document(db_session, sample_document.doc_id)
        
        assert len(results) == 2
        assert all(task.doc_id == sample_document.doc_id for task in results)


class TestHealthService:
    """Test HealthService."""
    
    @patch('app.services.health_service.engine')
    @patch('redis.Redis')
    async def test_check_health_healthy(self, mock_redis, mock_engine, db_session: Session):
        """Test health check when all services are healthy."""
        service = HealthService()
        
        # Mock database connection
        mock_conn = Mock()
        mock_conn.execute.return_value = None
        mock_engine.connect.return_value.__enter__.return_value = mock_conn
        
        # Mock Redis
        mock_redis_instance = Mock()
        mock_redis_instance.ping.return_value = True
        mock_redis.return_value = mock_redis_instance
        
        result = await service.check_health()
        
        assert result.status == "healthy"
        assert result.database is True
        assert result.redis is True
        assert result.services["database"] is True
        assert result.services["redis"] is True
    
    @patch('app.services.health_service.engine')
    @patch('redis.Redis')
    async def test_check_health_unhealthy(self, mock_redis, mock_engine, db_session: Session):
        """Test health check when services are unhealthy."""
        service = HealthService()
        
        # Mock database connection failure
        mock_engine.connect.side_effect = Exception("Database connection failed")
        
        # Mock Redis failure
        mock_redis_instance = Mock()
        mock_redis_instance.ping.side_effect = Exception("Redis connection failed")
        mock_redis.return_value = mock_redis_instance
        
        result = await service.check_health()
        
        assert result.status == "unhealthy"
        assert result.database is False
        assert result.redis is False
        assert result.services["database"] is False
        assert result.services["redis"] is False


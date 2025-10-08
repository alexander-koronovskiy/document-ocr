"""Tests for API endpoints."""

import pytest
from fastapi.testclient import TestClient
from unittest.mock import patch, Mock
from sqlalchemy.orm import Session
from io import BytesIO

from app.schemas import ContentType


class TestHealthEndpoints:
    """Test health check endpoints."""
    
    def test_root_endpoint(self, client: TestClient):
        """Test root endpoint."""
        response = client.get("/")
        
        assert response.status_code == 200
        data = response.json()
        assert "message" in data
        assert "version" in data
        assert "docs" in data
    
    @patch('app.services.health_service.HealthService.check_health')
    def test_health_check(self, mock_health, client: TestClient):
        """Test health check endpoint."""
        mock_health.return_value = Mock(
            status="healthy",
            timestamp="2023-01-01T00:00:00",
            version="1.0.0",
            database=True,
            redis=True,
            services={"database": True, "redis": True}
        )
        
        response = client.get("/health")
        
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert data["database"] is True
        assert data["redis"] is True


class TestDocumentEndpoints:
    """Test document endpoints."""
    
    def test_create_document(self, client: TestClient):
        """Test creating a document."""
        document_data = {
            "title": "Test Document",
            "author": "Test Author",
            "content_type": "document",
            "tags": {"category": "test"}
        }
        
        response = client.post("/documents", json=document_data)
        
        assert response.status_code == 200
        data = response.json()
        assert data["title"] == "Test Document"
        assert data["author"] == "Test Author"
        assert data["content_type"] == "document"
        assert data["processing_status"] == "pending"
    
    def test_get_document(self, client: TestClient, sample_document):
        """Test getting a document by ID."""
        response = client.get(f"/documents/{sample_document.doc_id}")
        
        assert response.status_code == 200
        data = response.json()
        assert data["doc_id"] == sample_document.doc_id
        assert data["title"] == sample_document.title
    
    def test_get_nonexistent_document(self, client: TestClient):
        """Test getting a non-existent document."""
        response = client.get("/documents/non-existent-id")
        
        assert response.status_code == 404
        data = response.json()
        assert data["error"] == "Not Found"
    
    def test_update_document(self, client: TestClient, sample_document):
        """Test updating a document."""
        update_data = {
            "title": "Updated Title",
            "author": "Updated Author"
        }
        
        response = client.put(f"/documents/{sample_document.doc_id}", json=update_data)
        
        assert response.status_code == 200
        data = response.json()
        assert data["title"] == "Updated Title"
        assert data["author"] == "Updated Author"
    
    def test_delete_document(self, client: TestClient, sample_document):
        """Test deleting a document."""
        response = client.delete(f"/documents/{sample_document.doc_id}")
        
        assert response.status_code == 200
        data = response.json()
        assert data["message"] == "Document deleted successfully"
    
    def test_list_documents(self, client: TestClient):
        """Test listing documents."""
        response = client.get("/documents")
        
        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, list)
    
    def test_list_documents_with_filters(self, client: TestClient):
        """Test listing documents with filters."""
        response = client.get("/documents?content_type=document&limit=5")
        
        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, list)


class TestFileUploadEndpoints:
    """Test file upload endpoints."""
    
    @patch('app.services.file_service.FileService.upload_file')
    def test_upload_file(self, mock_upload, client: TestClient):
        """Test file upload."""
        mock_upload.return_value = Mock(
            doc_id="test-doc-id",
            filename="test.pdf",
            content_type=ContentType.DOCUMENT,
            file_size=1024,
            task_id="test-task-id",
            message="File uploaded successfully"
        )
        
        # Create a test file
        file_content = b"PDF content"
        files = {"file": ("test.pdf", BytesIO(file_content), "application/pdf")}
        data = {
            "title": "Test Document",
            "author": "Test Author"
        }
        
        response = client.post("/upload", files=files, data=data)
        
        assert response.status_code == 200
        data = response.json()
        assert data["doc_id"] == "test-doc-id"
        assert data["filename"] == "test.pdf"
        assert data["content_type"] == "document"
    
    @patch('app.services.file_service.FileService.upload_file')
    def test_upload_file_error(self, mock_upload, client: TestClient):
        """Test file upload error handling."""
        mock_upload.side_effect = Exception("Upload failed")
        
        file_content = b"PDF content"
        files = {"file": ("test.pdf", BytesIO(file_content), "application/pdf")}
        
        response = client.post("/upload", files=files)
        
        assert response.status_code == 400
        data = response.json()
        assert "Upload failed" in data["detail"]


class TestSearchEndpoints:
    """Test search endpoints."""
    
    @patch('app.services.search_service.SearchService.search')
    def test_search_documents(self, mock_search, client: TestClient):
        """Test searching documents."""
        mock_search.return_value = ([], 0)
        
        search_data = {
            "query": "test content",
            "limit": 10
        }
        
        response = client.post("/search", json=search_data)
        
        assert response.status_code == 200
        data = response.json()
        assert "results" in data
        assert "total" in data
        assert "query" in data
        assert "processing_time" in data
    
    @patch('app.services.search_service.SearchService.get_suggestions')
    def test_search_suggestions(self, mock_suggestions, client: TestClient):
        """Test search suggestions."""
        mock_suggestions.return_value = ["test suggestion 1", "test suggestion 2"]
        
        response = client.get("/search/suggest?q=test&limit=5")
        
        assert response.status_code == 200
        data = response.json()
        assert "suggestions" in data
        assert len(data["suggestions"]) == 2


class TestTaskEndpoints:
    """Test task endpoints."""
    
    def test_get_task(self, client: TestClient, sample_processing_task):
        """Test getting a task by ID."""
        response = client.get(f"/tasks/{sample_processing_task.task_id}")
        
        assert response.status_code == 200
        data = response.json()
        assert data["task_id"] == sample_processing_task.task_id
        assert data["doc_id"] == sample_processing_task.doc_id
    
    def test_get_nonexistent_task(self, client: TestClient):
        """Test getting a non-existent task."""
        response = client.get("/tasks/non-existent-task")
        
        assert response.status_code == 404
        data = response.json()
        assert data["error"] == "Not Found"
    
    def test_list_tasks(self, client: TestClient):
        """Test listing tasks."""
        response = client.get("/tasks")
        
        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, list)
    
    def test_list_tasks_with_filters(self, client: TestClient):
        """Test listing tasks with filters."""
        response = client.get("/tasks?status=completed&limit=5")
        
        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, list)


class TestBatchProcessingEndpoints:
    """Test batch processing endpoints."""
    
    @patch('app.services.batch_processing_service.BatchProcessingService.process_existing_materials')
    def test_process_existing_materials(self, mock_process, client: TestClient):
        """Test processing existing materials."""
        mock_process.return_value = {
            "audio_files": [],
            "video_files": [],
            "errors": [],
            "total_processed": 0
        }
        
        response = client.post("/batch/process-materials")
        
        assert response.status_code == 200
        data = response.json()
        assert "message" in data
        assert "results" in data
    
    @patch('app.services.batch_processing_service.BatchProcessingService.import_processed_materials')
    def test_import_processed_materials(self, mock_import, client: TestClient):
        """Test importing processed materials."""
        mock_import.return_value = {
            "imported_audio": 0,
            "imported_video": 0,
            "imported_questions": 0,
            "errors": []
        }
        
        response = client.post("/batch/import-processed")
        
        assert response.status_code == 200
        data = response.json()
        assert "message" in data
        assert "results" in data


class TestStatisticsEndpoints:
    """Test statistics endpoints."""
    
    @patch('app.services.document_service.DocumentService.get_statistics')
    def test_get_statistics(self, mock_stats, client: TestClient):
        """Test getting statistics."""
        mock_stats.return_value = Mock(
            total_documents=10,
            documents_by_type={"document": 5, "audio": 3, "video": 2},
            total_pages=50,
            total_audio_segments=30,
            total_video_segments=20,
            processing_tasks={"pending": 2, "running": 1, "completed": 7},
            last_updated="2023-01-01T00:00:00"
        )
        
        response = client.get("/statistics")
        
        assert response.status_code == 200
        data = response.json()
        assert "total_documents" in data
        assert "documents_by_type" in data
        assert "processing_tasks" in data


class TestErrorHandling:
    """Test error handling."""
    
    def test_404_error(self, client: TestClient):
        """Test 404 error handling."""
        response = client.get("/nonexistent-endpoint")
        
        assert response.status_code == 404
        data = response.json()
        assert "error" in data
        assert "Not Found" in data["error"]
    
    def test_validation_error(self, client: TestClient):
        """Test validation error handling."""
        # Test with invalid data
        invalid_data = {
            "title": "",  # Empty title should fail validation
            "content_type": "invalid_type"
        }
        
        response = client.post("/documents", json=invalid_data)
        
        assert response.status_code == 422  # Validation error


class TestCORS:
    """Test CORS configuration."""
    
    def test_cors_headers(self, client: TestClient):
        """Test CORS headers are present."""
        response = client.options("/")
        
        # CORS headers should be present
        assert "access-control-allow-origin" in response.headers
        assert "access-control-allow-methods" in response.headers
        assert "access-control-allow-headers" in response.headers


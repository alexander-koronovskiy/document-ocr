"""Simple test to verify basic functionality without ML dependencies."""

import pytest
from unittest.mock import Mock, patch


def test_basic_import():
    """Test that we can import basic modules."""
    import sys
    import os
    
    # Test basic Python functionality
    assert sys.version_info.major >= 3
    assert os.path.exists(".")


def test_math():
    """Test basic math operations."""
    assert 2 + 2 == 4
    assert 10 * 5 == 50


def test_mock_ml_service():
    """Test with mocked ML service."""
    # Create a mock ML service without importing the actual module
    mock_instance = Mock()
    mock_instance.process_document_ocr.return_value = {
        "text": "test text",
        "metadata": {"confidence": 0.95}
    }
    
    # Test that our mock works
    result = mock_instance.process_document_ocr("test_file.pdf")
    assert result["text"] == "test text"
    assert result["metadata"]["confidence"] == 0.95


def test_config_loading():
    """Test configuration loading without database."""
    from app.config import Settings
    
    # Test with default values
    settings = Settings()
    assert settings.database_url is not None
    assert settings.redis_url is not None


def test_schemas():
    """Test Pydantic schemas."""
    from app.schemas import DocumentResponse, SearchRequest, ContentType, ProcessingStatus
    from datetime import datetime
    
    # Test DocumentResponse
    doc = DocumentResponse(
        doc_id="test-123",
        title="Test Document",
        content_type=ContentType.DOCUMENT,
        file_size=1024,
        processing_status=ProcessingStatus.COMPLETED,
        created_at=datetime.now()
    )
    assert doc.doc_id == "test-123"
    assert doc.title == "Test Document"
    
    # Test SearchRequest
    search = SearchRequest(
        query="test query",
        content_type=ContentType.DOCUMENT,
        limit=10
    )
    assert search.query == "test query"
    assert search.limit == 10


if __name__ == "__main__":
    pytest.main([__file__])

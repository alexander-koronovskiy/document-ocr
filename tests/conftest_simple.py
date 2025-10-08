"""Simple conftest without ML dependencies."""

import pytest
from unittest.mock import Mock, patch


@pytest.fixture
def mock_ml_service():
    """Mock ML service for testing."""
    with patch('app.services.ml_service.MLService') as mock:
        mock_instance = Mock()
        mock.return_value = mock_instance
        mock_instance.process_document_ocr.return_value = {
            "text": "test text",
            "metadata": {"confidence": 0.95}
        }
        mock_instance.process_audio_transcription.return_value = {
            "text": "transcribed audio",
            "segments": []
        }
        mock_instance.process_video_transcription.return_value = {
            "text": "transcribed video",
            "segments": []
        }
        yield mock_instance


@pytest.fixture
def mock_celery_app():
    """Mock Celery app for testing."""
    with patch('app.celery.celery_app') as mock:
        yield mock


@pytest.fixture
def mock_database():
    """Mock database session for testing."""
    with patch('app.database.get_db') as mock:
        mock_session = Mock()
        mock.return_value = mock_session
        yield mock_session

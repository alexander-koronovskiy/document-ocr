"""Tests for Celery tasks."""

import pytest
from unittest.mock import Mock, patch, MagicMock
from sqlalchemy.orm import Session
from pathlib import Path

from app.tasks.ocr_tasks import process_document_ocr, process_image_ocr
from app.tasks.audio_tasks import process_audio_transcription, process_audio_batch
from app.tasks.video_tasks import process_video_transcription, extract_video_questions
from app.tasks.telegram_tasks import process_telegram_content
from app.models import Document, ProcessingTask


class TestOCRTasks:
    """Test OCR tasks."""
    
    @patch('app.tasks.ocr_tasks.MLService')
    @patch('app.tasks.ocr_tasks.SessionLocal')
    def test_process_document_ocr_success(self, mock_session_local, mock_ml_service, sample_document):
        """Test successful document OCR processing."""
        # Mock database session
        mock_db = Mock()
        mock_db.query.return_value.filter.return_value.first.return_value = sample_document
        mock_session_local.return_value.__enter__.return_value = mock_db
        
        # Mock ML service
        mock_ml_instance = Mock()
        mock_ml_instance.process_document_ocr.return_value = [
            {
                "page_no": 1,
                "text": "Test OCR text",
                "tsv": "test ocr text",
                "metadata": {"confidence": 0.95},
                "processing_time": 1.0
            }
        ]
        mock_ml_service.return_value = mock_ml_instance
        
        # Mock task
        mock_task = Mock()
        mock_task.request.id = "test-task-id"
        
        result = process_document_ocr(mock_task, sample_document.doc_id, "/test/path/document.pdf")
        
        assert result["status"] == "completed"
        assert result["doc_id"] == sample_document.doc_id
        assert result["pages_processed"] == 1
        mock_ml_instance.process_document_ocr.assert_called_once()
    
    @patch('app.tasks.ocr_tasks.MLService')
    @patch('app.tasks.ocr_tasks.SessionLocal')
    def test_process_document_ocr_error(self, mock_session_local, mock_ml_service):
        """Test document OCR processing with error."""
        # Mock database session
        mock_db = Mock()
        mock_db.query.return_value.filter.return_value.first.return_value = None
        mock_session_local.return_value.__enter__.return_value = mock_db
        
        # Mock ML service
        mock_ml_instance = Mock()
        mock_ml_service.return_value = mock_ml_instance
        
        # Mock task
        mock_task = Mock()
        mock_task.request.id = "test-task-id"
        
        with pytest.raises(ValueError):
            process_document_ocr(mock_task, "non-existent-doc", "/test/path/document.pdf")
    
    @patch('app.tasks.ocr_tasks.MLService')
    @patch('app.tasks.ocr_tasks.SessionLocal')
    def test_process_image_ocr(self, mock_session_local, mock_ml_service):
        """Test image OCR processing."""
        # Mock database session
        mock_db = Mock()
        mock_session_local.return_value.__enter__.return_value = mock_db
        
        # Mock ML service
        mock_ml_instance = Mock()
        mock_ml_instance.process_image_ocr.return_value = {
            "page_no": 1,
            "text": "Test image OCR text",
            "tsv": "test image ocr text",
            "metadata": {"confidence": 0.90},
            "processing_time": 0.5
        }
        mock_ml_service.return_value = mock_ml_instance
        
        # Mock task
        mock_task = Mock()
        mock_task.request.id = "test-task-id"
        
        result = process_image_ocr(mock_task, "test-doc-id", "/test/path/image.jpg")
        
        assert result["status"] == "completed"
        assert result["doc_id"] == "test-doc-id"
        assert result["text_length"] > 0
        mock_ml_instance.process_image_ocr.assert_called_once()


class TestAudioTasks:
    """Test audio tasks."""
    
    @patch('app.tasks.audio_tasks.MLService')
    @patch('app.tasks.audio_tasks.SessionLocal')
    def test_process_audio_transcription_success(self, mock_session_local, mock_ml_service, sample_document):
        """Test successful audio transcription."""
        # Mock database session
        mock_db = Mock()
        mock_db.query.return_value.filter.return_value.first.return_value = sample_document
        mock_session_local.return_value.__enter__.return_value = mock_db
        
        # Mock ML service
        mock_ml_instance = Mock()
        mock_ml_instance.process_audio_transcription.return_value = [
            {
                "start_time": 0.0,
                "end_time": 10.0,
                "text": "Test audio transcription",
                "tsv": "test audio transcription",
                "confidence": 0.95,
                "processing_time": 2.0
            }
        ]
        mock_ml_service.return_value = mock_ml_instance
        
        # Mock task
        mock_task = Mock()
        mock_task.request.id = "test-task-id"
        
        result = process_audio_transcription(mock_task, sample_document.doc_id, "/test/path/audio.wav")
        
        assert result["status"] == "completed"
        assert result["doc_id"] == sample_document.doc_id
        assert result["segments_processed"] == 1
        mock_ml_instance.process_audio_transcription.assert_called_once()
    
    @patch('app.tasks.audio_tasks.MLService')
    @patch('app.tasks.audio_tasks.SessionLocal')
    def test_process_audio_batch(self, mock_session_local, mock_ml_service):
        """Test batch audio processing."""
        # Mock database session
        mock_db = Mock()
        mock_session_local.return_value.__enter__.return_value = mock_db
        
        # Mock ML service
        mock_ml_instance = Mock()
        mock_ml_instance.process_audio_transcription.return_value = [
            {
                "start_time": 0.0,
                "end_time": 10.0,
                "text": "Test transcription",
                "tsv": "test transcription",
                "confidence": 0.90,
                "processing_time": 1.0
            }
        ]
        mock_ml_service.return_value = mock_ml_instance
        
        # Mock task
        mock_task = Mock()
        mock_task.request.id = "test-task-id"
        
        file_paths = ["/test/audio1.wav", "/test/audio2.wav"]
        result = process_audio_batch(mock_task, file_paths)
        
        assert result["status"] == "completed"
        assert result["total_files"] == 2
        assert result["successful"] == 2
        assert result["failed"] == 0
        assert len(result["results"]) == 2


class TestVideoTasks:
    """Test video tasks."""
    
    @patch('app.tasks.video_tasks.MLService')
    @patch('app.tasks.video_tasks.SessionLocal')
    def test_process_video_transcription_success(self, mock_session_local, mock_ml_service, sample_document):
        """Test successful video transcription."""
        # Mock database session
        mock_db = Mock()
        mock_db.query.return_value.filter.return_value.first.return_value = sample_document
        mock_session_local.return_value.__enter__.return_value = mock_db
        
        # Mock ML service
        mock_ml_instance = Mock()
        mock_ml_instance.process_video_transcription.return_value = [
            {
                "start_time": 0.0,
                "end_time": 15.0,
                "text": "Test video transcription",
                "tsv": "test video transcription",
                "is_question": True,
                "confidence": 0.90,
                "processing_time": 3.0
            }
        ]
        mock_ml_service.return_value = mock_ml_instance
        
        # Mock task
        mock_task = Mock()
        mock_task.request.id = "test-task-id"
        
        result = process_video_transcription(mock_task, sample_document.doc_id, "/test/path/video.mp4")
        
        assert result["status"] == "completed"
        assert result["doc_id"] == sample_document.doc_id
        assert result["segments_processed"] == 1
        assert result["questions_found"] == 1
        mock_ml_instance.process_video_transcription.assert_called_once()
    
    @patch('app.tasks.video_tasks.MLService')
    @patch('app.tasks.video_tasks.SessionLocal')
    def test_extract_video_questions(self, mock_session_local, mock_ml_service):
        """Test video question extraction."""
        # Mock database session
        mock_db = Mock()
        mock_session_local.return_value.__enter__.return_value = mock_db
        
        # Mock ML service
        mock_ml_instance = Mock()
        mock_ml_instance.extract_video_questions.return_value = [
            {
                "start_time": 0.0,
                "end_time": 5.0,
                "text": "What is the main topic?",
                "tsv": "what main topic",
                "is_question": True,
                "confidence": 0.95,
                "processing_time": 1.0
            }
        ]
        mock_ml_service.return_value = mock_ml_instance
        
        # Mock task
        mock_task = Mock()
        mock_task.request.id = "test-task-id"
        
        result = extract_video_questions(mock_task, "test-doc-id", "/test/path/video.mp4")
        
        assert result["status"] == "completed"
        assert result["doc_id"] == "test-doc-id"
        assert result["questions_found"] == 1
        mock_ml_instance.extract_video_questions.assert_called_once()
    
    @patch('app.tasks.video_tasks.MLService')
    @patch('app.tasks.video_tasks.SessionLocal')
    def test_process_video_batch(self, mock_session_local, mock_ml_service):
        """Test batch video processing."""
        # Mock database session
        mock_db = Mock()
        mock_session_local.return_value.__enter__.return_value = mock_db
        
        # Mock ML service
        mock_ml_instance = Mock()
        mock_ml_instance.process_video_transcription.return_value = [
            {
                "start_time": 0.0,
                "end_time": 10.0,
                "text": "Test video transcription",
                "tsv": "test video transcription",
                "is_question": False,
                "confidence": 0.85,
                "processing_time": 2.0
            }
        ]
        mock_ml_service.return_value = mock_ml_instance
        
        # Mock task
        mock_task = Mock()
        mock_task.request.id = "test-task-id"
        
        file_paths = ["/test/video1.mp4", "/test/video2.mp4"]
        result = process_video_batch(mock_task, file_paths)
        
        assert result["status"] == "completed"
        assert result["total_files"] == 2
        assert result["successful"] == 2
        assert result["failed"] == 0
        assert len(result["results"]) == 2


class TestTelegramTasks:
    """Test Telegram tasks."""
    
    @patch('app.tasks.telegram_tasks.requests.get')
    @patch('app.tasks.telegram_tasks.SessionLocal')
    def test_process_telegram_content_success(self, mock_session_local, mock_requests, sample_document):
        """Test successful Telegram content processing."""
        # Mock database session
        mock_db = Mock()
        mock_db.query.return_value.filter.return_value.first.return_value = sample_document
        mock_session_local.return_value.__enter__.return_value = mock_db
        
        # Mock HTTP requests
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.text = "<html><body>Test Telegram content</body></html>"
        mock_requests.return_value = mock_response
        
        # Mock task
        mock_task = Mock()
        mock_task.request.id = "test-task-id"
        
        result = process_telegram_content(mock_task, sample_document.doc_id, "https://t.me/test")
        
        assert result["status"] == "completed"
        assert result["doc_id"] == sample_document.doc_id
        assert result["url"] == "https://t.me/test"
        assert result["content_length"] > 0
        mock_requests.assert_called()
    
    @patch('app.tasks.telegram_tasks.requests.get')
    @patch('app.tasks.telegram_tasks.SessionLocal')
    def test_process_telegram_content_error(self, mock_session_local, mock_requests):
        """Test Telegram content processing with error."""
        # Mock database session
        mock_db = Mock()
        mock_db.query.return_value.filter.return_value.first.return_value = None
        mock_session_local.return_value.__enter__.return_value = mock_db
        
        # Mock HTTP requests failure
        mock_requests.side_effect = Exception("Network error")
        
        # Mock task
        mock_task = Mock()
        mock_task.request.id = "test-task-id"
        
        with pytest.raises(ValueError):
            process_telegram_content(mock_task, "non-existent-doc", "https://t.me/test")


class TestTaskErrorHandling:
    """Test task error handling."""
    
    @patch('app.tasks.ocr_tasks.MLService')
    @patch('app.tasks.ocr_tasks.SessionLocal')
    def test_task_retry_on_error(self, mock_session_local, mock_ml_service, sample_document):
        """Test task retry on error."""
        # Mock database session
        mock_db = Mock()
        mock_db.query.return_value.filter.return_value.first.return_value = sample_document
        mock_session_local.return_value.__enter__.return_value = mock_db
        
        # Mock ML service to raise exception
        mock_ml_instance = Mock()
        mock_ml_instance.process_document_ocr.side_effect = Exception("OCR failed")
        mock_ml_service.return_value = mock_ml_instance
        
        # Mock task with retry method
        mock_task = Mock()
        mock_task.request.id = "test-task-id"
        mock_task.retry = Mock(side_effect=Exception("Retry failed"))
        
        with pytest.raises(Exception):
            process_document_ocr(mock_task, sample_document.doc_id, "/test/path/document.pdf")
        
        # Verify retry was called
        mock_task.retry.assert_called_once()
    
    @patch('app.tasks.ocr_tasks.MLService')
    @patch('app.tasks.ocr_tasks.SessionLocal')
    def test_task_database_error_handling(self, mock_session_local, mock_ml_service):
        """Test task database error handling."""
        # Mock database session to raise exception
        mock_db = Mock()
        mock_db.query.side_effect = Exception("Database error")
        mock_session_local.return_value.__enter__.return_value = mock_db
        
        # Mock ML service
        mock_ml_instance = Mock()
        mock_ml_service.return_value = mock_ml_instance
        
        # Mock task
        mock_task = Mock()
        mock_task.request.id = "test-task-id"
        mock_task.retry = Mock(side_effect=Exception("Retry failed"))
        
        with pytest.raises(Exception):
            process_document_ocr(mock_task, "test-doc-id", "/test/path/document.pdf")


class TestTaskProgressTracking:
    """Test task progress tracking."""
    
    @patch('app.tasks.ocr_tasks.MLService')
    @patch('app.tasks.ocr_tasks.SessionLocal')
    def test_task_progress_updates(self, mock_session_local, mock_ml_service, sample_document):
        """Test task progress updates."""
        # Mock database session
        mock_db = Mock()
        mock_db.query.return_value.filter.return_value.first.return_value = sample_document
        mock_session_local.return_value.__enter__.return_value = mock_db
        
        # Mock ML service
        mock_ml_instance = Mock()
        mock_ml_instance.process_document_ocr.return_value = [
            {
                "page_no": 1,
                "text": "Test OCR text",
                "tsv": "test ocr text",
                "metadata": {"confidence": 0.95},
                "processing_time": 1.0
            }
        ]
        mock_ml_service.return_value = mock_ml_instance
        
        # Mock task with update_state method
        mock_task = Mock()
        mock_task.request.id = "test-task-id"
        mock_task.update_state = Mock()
        
        result = process_document_ocr(mock_task, sample_document.doc_id, "/test/path/document.pdf")
        
        # Verify progress updates were called
        assert mock_task.update_state.call_count >= 1
        assert result["status"] == "completed"


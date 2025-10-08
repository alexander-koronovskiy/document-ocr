"""Tests for ML service."""

import pytest
from unittest.mock import Mock, patch, MagicMock
from pathlib import Path
import tempfile
import os

from app.services.ml_service import MLService


class TestMLService:
    """Test MLService."""
    
    def test_init(self):
        """Test MLService initialization."""
        with patch('app.services.ml_service.spacy.load') as mock_spacy:
            mock_spacy.return_value = Mock()
            
            service = MLService()
            
            assert service.tesseract_cmd is None
            assert service.whisper_model is None
            assert service.nlp is not None
            mock_spacy.assert_called_once_with("ru_core_news_sm")
    
    def test_find_tesseract_success(self):
        """Test finding Tesseract command."""
        with patch('subprocess.run') as mock_run:
            mock_result = Mock()
            mock_result.returncode = 0
            mock_result.stdout = "tesseract 5.0.0"
            mock_run.return_value = mock_result
            
            service = MLService()
            service._find_tesseract()
            
            assert service.tesseract_cmd is not None
            mock_run.assert_called()
    
    def test_find_tesseract_failure(self):
        """Test Tesseract not found."""
        with patch('subprocess.run') as mock_run:
            mock_run.side_effect = FileNotFoundError()
            
            service = MLService()
            
            with pytest.raises(RuntimeError, match="Tesseract not found"):
                service._find_tesseract()
    
    @patch('app.services.ml_service.cv2.imread')
    @patch('app.services.ml_service.cv2.cvtColor')
    @patch('app.services.ml_service.cv2.fastNlMeansDenoising')
    @patch('app.services.ml_service.cv2.adaptiveThreshold')
    def test_preprocess_image(self, mock_threshold, mock_denoise, mock_cvt, mock_imread, temp_dir):
        """Test image preprocessing."""
        # Mock OpenCV functions
        mock_imread.return_value = Mock()
        mock_cvt.return_value = Mock()
        mock_denoise.return_value = Mock()
        mock_threshold.return_value = (None, Mock())
        
        service = MLService()
        
        # Create a dummy image file
        image_path = temp_dir / "test.jpg"
        image_path.write_bytes(b"dummy image data")
        
        result = service._preprocess_image(str(image_path))
        
        mock_imread.assert_called_once_with(str(image_path))
        mock_cvt.assert_called_once()
        mock_denoise.assert_called_once()
        mock_threshold.assert_called_once()
    
    @patch('app.services.ml_service.MLService._run_tesseract')
    @patch('app.services.ml_service.MLService._preprocess_image')
    def test_process_image_ocr_single(self, mock_preprocess, mock_tesseract, temp_dir):
        """Test single image OCR processing."""
        # Mock preprocessing
        mock_preprocess.return_value = Mock()
        
        # Mock Tesseract
        mock_tesseract.return_value = {
            "text": "Test OCR text",
            "confidences": [95, 90, 85]
        }
        
        service = MLService()
        service.tesseract_cmd = "tesseract"
        
        # Create a dummy image file
        image_path = temp_dir / "test.jpg"
        image_path.write_bytes(b"dummy image data")
        
        result = service._process_image_ocr_single(str(image_path), 1)
        
        assert result["page_no"] == 1
        assert result["text"] == "Test OCR text"
        assert result["tsv"] == "Test OCR text"
        assert result["metadata"]["avg_confidence"] == 90.0
        assert result["metadata"]["ocr_engine"] == "tesseract"
        mock_preprocess.assert_called_once()
        mock_tesseract.assert_called_once()
    
    @patch('subprocess.run')
    def test_run_tesseract_success(self, mock_run):
        """Test successful Tesseract execution."""
        # Mock Tesseract output
        mock_result = Mock()
        mock_result.returncode = 0
        mock_result.stdout = "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext\n1\t1\t0\t0\t0\t0\t0\t0\t100\t20\t95\tTest OCR text"
        mock_run.return_value = mock_result
        
        service = MLService()
        service.tesseract_cmd = "tesseract"
        
        result = service._run_tesseract("/test/image.png")
        
        assert result["text"] == "Test OCR text"
        assert result["confidences"] == [95]
        mock_run.assert_called_once()
    
    @patch('subprocess.run')
    def test_run_tesseract_failure(self, mock_run):
        """Test Tesseract execution failure."""
        # Mock Tesseract failure
        mock_result = Mock()
        mock_result.returncode = 1
        mock_result.stderr = "Tesseract error"
        mock_run.return_value = mock_result
        
        service = MLService()
        service.tesseract_cmd = "tesseract"
        
        with pytest.raises(Exception):
            service._run_tesseract("/test/image.png")
    
    @patch('subprocess.run')
    def test_run_tesseract_timeout(self, mock_run):
        """Test Tesseract timeout."""
        # Mock Tesseract timeout
        mock_run.side_effect = Exception("Timeout")
        
        service = MLService()
        service.tesseract_cmd = "tesseract"
        
        with pytest.raises(Exception):
            service._run_tesseract("/test/image.png")
    
    @patch('app.services.ml_service.MLService._load_whisper_model')
    def test_process_audio_transcription(self, mock_load_whisper, temp_dir):
        """Test audio transcription processing."""
        # Mock Whisper model
        mock_model = Mock()
        mock_segment = Mock()
        mock_segment.start = 0.0
        mock_segment.end = 10.0
        mock_segment.text = "Test audio transcription"
        mock_segment.avg_logprob = -0.5
        
        mock_model.transcribe.return_value = ([mock_segment], None)
        mock_load_whisper.return_value = mock_model
        
        service = MLService()
        service.whisper_model = mock_model
        
        # Create a dummy audio file
        audio_path = temp_dir / "test.wav"
        audio_path.write_bytes(b"dummy audio data")
        
        result = service.process_audio_transcription(str(audio_path))
        
        assert len(result) == 1
        assert result[0]["start_time"] == 0.0
        assert result[0]["end_time"] == 10.0
        assert result[0]["text"] == "Test audio transcription"
        assert result[0]["confidence"] == -0.5
        mock_model.transcribe.assert_called_once()
    
    @patch('app.services.ml_service.MLService._load_whisper_model')
    def test_process_video_transcription(self, mock_load_whisper, temp_dir):
        """Test video transcription processing."""
        # Mock Whisper model
        mock_model = Mock()
        mock_segment = Mock()
        mock_segment.start = 0.0
        mock_segment.end = 15.0
        mock_segment.text = "What is the main topic?"
        mock_segment.avg_logprob = -0.3
        
        mock_model.transcribe.return_value = ([mock_segment], None)
        mock_load_whisper.return_value = mock_model
        
        service = MLService()
        service.whisper_model = mock_model
        
        # Create a dummy video file
        video_path = temp_dir / "test.mp4"
        video_path.write_bytes(b"dummy video data")
        
        result = service.process_video_transcription(str(video_path))
        
        assert len(result) == 1
        assert result[0]["start_time"] == 0.0
        assert result[0]["end_time"] == 15.0
        assert result[0]["text"] == "What is the main topic?"
        assert result[0]["is_question"] is True
        assert result[0]["confidence"] == -0.3
        mock_model.transcribe.assert_called_once()
    
    def test_detect_question(self):
        """Test question detection."""
        service = MLService()
        
        # Test question cases
        assert service._detect_question("What is the main topic?") is True
        assert service._detect_question("How does this work?") is True
        assert service._detect_question("Почему это происходит?") is True
        assert service._detect_question("Объясните принцип работы") is True
        assert service._detect_question("Решите эту задачу") is True
        
        # Test non-question cases
        assert service._detect_question("This is a statement.") is False
        assert service._detect_question("Простое утверждение") is False
        assert service._detect_question("") is False
        assert service._detect_question("   ") is False
    
    def test_create_tsvector(self):
        """Test tsvector creation."""
        service = MLService()
        
        # Test normal text
        result = service._create_tsvector("Test text for search")
        assert result == "Test text for search"
        
        # Test empty text
        result = service._create_tsvector("")
        assert result == ""
        
        # Test None text
        result = service._create_tsvector(None)
        assert result == ""
    
    def test_normalize_text(self):
        """Test text normalization."""
        service = MLService()
        
        # Test normal text
        result = service.normalize_text("  Test   text  with   spaces  ")
        assert result == "Test text with spaces"
        
        # Test text with newlines
        result = service.normalize_text("Test\ntext\nwith\nnewlines")
        assert result == "Test text with newlines"
        
        # Test empty text
        result = service.normalize_text("")
        assert result == ""
        
        # Test None text
        result = service.normalize_text(None)
        assert result == ""
    
    def test_get_file_hash(self, temp_dir):
        """Test file hash generation."""
        service = MLService()
        
        # Create a test file
        test_file = temp_dir / "test.txt"
        test_file.write_text("test content")
        
        # Get hash
        hash1 = service.get_file_hash(str(test_file))
        hash2 = service.get_file_hash(str(test_file))
        
        assert hash1 == hash2
        assert len(hash1) == 32  # MD5 hash length
        
        # Test with non-existent file
        hash3 = service.get_file_hash("/non/existent/file.txt")
        assert hash3 == ""


class TestMLServiceIntegration:
    """Test ML service integration."""
    
    @patch('app.services.ml_service.MLService._load_whisper_model')
    @patch('app.services.ml_service.MLService._run_tesseract')
    @patch('app.services.ml_service.MLService._preprocess_image')
    def test_process_document_ocr_integration(self, mock_preprocess, mock_tesseract, mock_whisper, temp_dir):
        """Test document OCR processing integration."""
        # Mock preprocessing
        mock_preprocess.return_value = Mock()
        
        # Mock Tesseract
        mock_tesseract.return_value = {
            "text": "Test document content",
            "confidences": [95, 90]
        }
        
        service = MLService()
        service.tesseract_cmd = "tesseract"
        
        # Create a dummy PDF file
        pdf_path = temp_dir / "test.pdf"
        pdf_path.write_bytes(b"dummy PDF data")
        
        result = service.process_document_ocr(str(pdf_path))
        
        assert len(result) == 1
        assert result[0]["page_no"] == 1
        assert result[0]["text"] == "Test document content"
        assert result[0]["processing_time"] > 0
    
    @patch('app.services.ml_service.MLService._load_whisper_model')
    def test_process_audio_transcription_integration(self, mock_load_whisper, temp_dir):
        """Test audio transcription integration."""
        # Mock Whisper model
        mock_model = Mock()
        mock_segment1 = Mock()
        mock_segment1.start = 0.0
        mock_segment1.end = 5.0
        mock_segment1.text = "First segment"
        mock_segment1.avg_logprob = -0.5
        
        mock_segment2 = Mock()
        mock_segment2.start = 5.0
        mock_segment2.end = 10.0
        mock_segment2.text = "Second segment"
        mock_segment2.avg_logprob = -0.3
        
        mock_model.transcribe.return_value = ([mock_segment1, mock_segment2], None)
        mock_load_whisper.return_value = mock_model
        
        service = MLService()
        service.whisper_model = mock_model
        
        # Create a dummy audio file
        audio_path = temp_dir / "test.wav"
        audio_path.write_bytes(b"dummy audio data")
        
        result = service.process_audio_transcription(str(audio_path))
        
        assert len(result) == 2
        assert result[0]["start_time"] == 0.0
        assert result[0]["end_time"] == 5.0
        assert result[0]["text"] == "First segment"
        assert result[1]["start_time"] == 5.0
        assert result[1]["end_time"] == 10.0
        assert result[1]["text"] == "Second segment"
    
    @patch('app.services.ml_service.MLService._load_whisper_model')
    def test_extract_video_questions_integration(self, mock_load_whisper, temp_dir):
        """Test video question extraction integration."""
        # Mock Whisper model
        mock_model = Mock()
        mock_segment1 = Mock()
        mock_segment1.start = 0.0
        mock_segment1.end = 5.0
        mock_segment1.text = "What is the main topic?"
        mock_segment1.avg_logprob = -0.2
        
        mock_segment2 = Mock()
        mock_segment2.start = 5.0
        mock_segment2.end = 10.0
        mock_segment2.text = "This is a statement."
        mock_segment2.avg_logprob = -0.4
        
        mock_model.transcribe.return_value = ([mock_segment1, mock_segment2], None)
        mock_load_whisper.return_value = mock_model
        
        service = MLService()
        service.whisper_model = mock_model
        
        # Create a dummy video file
        video_path = temp_dir / "test.mp4"
        video_path.write_bytes(b"dummy video data")
        
        result = service.extract_video_questions(str(video_path))
        
        assert len(result) == 1  # Only the question segment
        assert result[0]["text"] == "What is the main topic?"
        assert result[0]["is_question"] is True


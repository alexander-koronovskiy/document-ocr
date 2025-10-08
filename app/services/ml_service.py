"""ML service for OCR, transcription, and text processing."""

import logging
import time
import re
from pathlib import Path
from typing import List, Dict, Any, Optional
import hashlib
import json

import cv2
import numpy as np
from PIL import Image
import spacy
from sqlalchemy import text
import subprocess
import tempfile
import os

from app.config import settings

logger = logging.getLogger(__name__)


class MLService:
    """Service for ML operations."""
    
    def __init__(self):
        self.tesseract_cmd = None
        self.whisper_model = None
        self.nlp = None
        self._load_models()
    
    def _load_models(self):
        """Load ML models."""
        try:
            # Load spaCy model
            self.nlp = spacy.load("ru_core_news_sm")
            logger.info("spaCy model loaded successfully")
            
            # Find Tesseract command
            self._find_tesseract()
            
            # Load Whisper model (lazy loading)
            logger.info("Whisper model will be loaded on first use")
            
        except Exception as e:
            logger.error(f"Failed to load models: {e}")
            raise
    
    def _find_tesseract(self):
        """Find Tesseract command."""
        tesseract_candidates = [
            "tesseract",
            "/usr/bin/tesseract",
            "/usr/local/bin/tesseract",
            r"C:\Program Files\Tesseract-OCR\tesseract.exe",
            r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
            r"D:\Program Files\Tesseract-OCR\tesseract.exe",
        ]
        
        for cmd in tesseract_candidates:
            try:
                result = subprocess.run(
                    [cmd, "--version"], 
                    capture_output=True, 
                    text=True, 
                    timeout=5
                )
                if result.returncode == 0:
                    self.tesseract_cmd = cmd
                    logger.info(f"Tesseract found: {cmd}")
                    return
            except (subprocess.TimeoutExpired, FileNotFoundError, OSError):
                continue
        
        raise RuntimeError("Tesseract not found. Please install Tesseract OCR.")
    
    def _load_whisper_model(self):
        """Load Whisper model on demand."""
        if self.whisper_model is None:
            try:
                from faster_whisper import WhisperModel
                self.whisper_model = WhisperModel(
                    settings.whisper_model_size,
                    device="cuda" if settings.use_gpu else "cpu",
                    compute_type="float16" if settings.use_gpu else "int8"
                )
                logger.info("Whisper model loaded successfully")
            except Exception as e:
                logger.error(f"Failed to load Whisper model: {e}")
                raise
    
    def process_document_ocr(self, file_path: str) -> List[Dict[str, Any]]:
        """Process document with OCR using Tesseract."""
        start_time = time.time()
        
        try:
            # Process PDF or image
            if file_path.lower().endswith('.pdf'):
                pages_data = self._process_pdf_ocr(file_path)
            else:
                pages_data = [self._process_image_ocr_single(file_path, page_no=1)]
            
            processing_time = time.time() - start_time
            
            # Add processing time to each page
            for page_data in pages_data:
                page_data["processing_time"] = processing_time / len(pages_data)
            
            return pages_data
            
        except Exception as e:
            logger.error(f"OCR processing failed: {e}")
            raise
    
    def process_image_ocr(self, image_path: str) -> Dict[str, Any]:
        """Process single image with OCR using Tesseract."""
        start_time = time.time()
        
        try:
            page_data = self._process_image_ocr_single(image_path, page_no=1)
            page_data["processing_time"] = time.time() - start_time
            
            return page_data
            
        except Exception as e:
            logger.error(f"Image OCR processing failed: {e}")
            raise
    
    def _process_image_ocr_single(self, image_path: str, page_no: int) -> Dict[str, Any]:
        """Process single image with Tesseract OCR."""
        # Preprocess image
        processed_image = self._preprocess_image(image_path)
        
        # Save preprocessed image to temporary file
        with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as tmp_file:
            cv2.imwrite(tmp_file.name, processed_image)
            temp_path = tmp_file.name
        
        try:
            # Run Tesseract OCR
            result = self._run_tesseract(temp_path)
            
            # Extract text and metadata
            full_text = result.get("text", "")
            confidences = result.get("confidences", [])
            
            # Create tsvector for search
            tsv = self._create_tsvector(full_text)
            
            # Create metadata
            metadata = {
                "confidences": confidences,
                "avg_confidence": np.mean(confidences) if confidences else 0.0,
                "text_lines_count": len(full_text.split('\n')),
                "ocr_engine": "tesseract"
            }
            
            return {
                "page_no": page_no,
                "text": full_text,
                "tsv": tsv,
                "metadata": metadata
            }
            
        finally:
            # Clean up temporary file
            if os.path.exists(temp_path):
                os.unlink(temp_path)
    
    def _run_tesseract(self, image_path: str) -> Dict[str, Any]:
        """Run Tesseract OCR on image."""
        try:
            # Run Tesseract with confidence data
            cmd = [
                self.tesseract_cmd,
                image_path,
                "stdout",
                "-l", "rus+eng",  # Russian and English
                "--psm", "3",     # Fully automatic page segmentation
                "-c", "tessedit_char_whitelist=0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyzАБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯабвгдеёжзийклмнопрстуфхцчшщъыьэюя.,!?;:()[]{}'\"- ",
                "tsv"  # Output in TSV format for confidence data
            ]
            
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=60,
                check=True
            )
            
            # Parse TSV output for confidence data
            lines = result.stdout.strip().split('\n')
            text_lines = []
            confidences = []
            
            for line in lines[1:]:  # Skip header
                if line.strip():
                    parts = line.split('\t')
                    if len(parts) >= 12:  # TSV format has 12 columns
                        text = parts[11] if len(parts) > 11 else ""
                        confidence = int(parts[10]) if len(parts) > 10 and parts[10].isdigit() else 0
                        
                        if text.strip():
                            text_lines.append(text)
                            confidences.append(confidence)
            
            full_text = "\n".join(text_lines)
            
            return {
                "text": full_text,
                "confidences": confidences
            }
            
        except subprocess.CalledProcessError as e:
            logger.error(f"Tesseract failed: {e.stderr}")
            raise
        except subprocess.TimeoutExpired:
            logger.error("Tesseract timeout")
            raise
        except Exception as e:
            logger.error(f"Tesseract error: {e}")
            raise
    
    def _process_pdf_ocr(self, pdf_path: str) -> List[Dict[str, Any]]:
        """Process PDF with OCR."""
        # This is a simplified implementation
        # In production, you would use pdf2image or similar
        pages_data = []
        
        # For now, treat PDF as single image
        page_data = self._process_image_ocr_single(pdf_path, page_no=1)
        pages_data.append(page_data)
        
        return pages_data
    
    def _preprocess_image(self, image_path: str) -> np.ndarray:
        """Preprocess image for OCR."""
        # Load image
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not load image: {image_path}")
        
        # Convert to grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Apply denoising
        denoised = cv2.fastNlMeansDenoising(gray)
        
        # Apply adaptive thresholding
        thresh = cv2.adaptiveThreshold(
            denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
        )
        
        return thresh
    
    def process_audio_transcription(self, file_path: str) -> List[Dict[str, Any]]:
        """Process audio file with transcription."""
        start_time = time.time()
        
        try:
            self._load_whisper_model()
            
            # Transcribe audio
            segments, info = self.whisper_model.transcribe(
                file_path,
                language="ru",
                beam_size=1,
                best_of=1,
                temperature=0.0,
                condition_on_previous_text=False
            )
            
            segments_data = []
            for segment in segments:
                if hasattr(segment, "text") and segment.text.strip():
                    # Create tsvector for search
                    tsv = self._create_tsvector(segment.text)
                    
                    segments_data.append({
                        "start_time": segment.start,
                        "end_time": segment.end,
                        "text": segment.text,
                        "tsv": tsv,
                        "confidence": getattr(segment, "avg_logprob", 0.0),
                        "processing_time": (time.time() - start_time) / len(segments_data) if segments_data else 0
                    })
            
            return segments_data
            
        except Exception as e:
            logger.error(f"Audio transcription failed: {e}")
            raise
    
    def process_video_transcription(self, file_path: str) -> List[Dict[str, Any]]:
        """Process video file with transcription and question detection."""
        start_time = time.time()
        
        try:
            self._load_whisper_model()
            
            # Transcribe video
            segments, info = self.whisper_model.transcribe(
                file_path,
                language="ru",
                beam_size=1,
                best_of=1,
                temperature=0.0,
                condition_on_previous_text=False
            )
            
            segments_data = []
            for segment in segments:
                if hasattr(segment, "text") and segment.text.strip():
                    # Detect if this is a question/task
                    is_question = self._detect_question(segment.text)
                    
                    # Create tsvector for search
                    tsv = self._create_tsvector(segment.text)
                    
                    segments_data.append({
                        "start_time": segment.start,
                        "end_time": segment.end,
                        "text": segment.text,
                        "tsv": tsv,
                        "is_question": is_question,
                        "confidence": getattr(segment, "avg_logprob", 0.0),
                        "processing_time": (time.time() - start_time) / len(segments_data) if segments_data else 0
                    })
            
            return segments_data
            
        except Exception as e:
            logger.error(f"Video transcription failed: {e}")
            raise
    
    def extract_video_questions(self, file_path: str) -> List[Dict[str, Any]]:
        """Extract questions and tasks from video content."""
        # First transcribe the video
        segments_data = self.process_video_transcription(file_path)
        
        # Filter only questions/tasks
        questions_data = [s for s in segments_data if s["is_question"]]
        
        return questions_data
    
    def _detect_question(self, text: str) -> bool:
        """Detect if text contains a question or task."""
        if not text or not text.strip():
            return False
        
        text_lower = text.lower().strip()
        
        # Question prefixes
        question_prefixes = [
            "что", "как", "почему", "зачем", "где", "когда",
            "какие", "какой", "какая", "каков", "сколько",
            "explain", "how", "why", "what", "when", "where", "which"
        ]
        
        # Task prefixes
        task_prefixes = [
            "опишите", "объясните", "поясните", "расскажите", "спроектируйте",
            "разработайте", "докажите", "решите", "напишите", "реализуйте",
            "найдите", "оцените", "design", "implement", "prove"
        ]
        
        # Check for question mark
        if "?" in text:
            return True
        
        # Check for prefixes
        for prefix in question_prefixes + task_prefixes:
            if text_lower.startswith(prefix):
                return True
        
        return False
    
    def _create_tsvector(self, text: str) -> str:
        """Create PostgreSQL tsvector for full-text search."""
        if not text or not text.strip():
            return ""
        
        # Clean and normalize text
        cleaned_text = re.sub(r'\s+', ' ', text.strip())
        
        # Use PostgreSQL to create tsvector
        # This is a simplified version - in production you'd use the database
        return cleaned_text
    
    def normalize_text(self, text: str) -> str:
        """Normalize text for processing."""
        if not text:
            return ""
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text.strip())
        
        # Normalize unicode
        text = text.encode('utf-8').decode('utf-8')
        
        return text
    
    def get_file_hash(self, file_path: str) -> str:
        """Get MD5 hash of file for caching."""
        try:
            with open(file_path, 'rb') as f:
                return hashlib.md5(f.read()).hexdigest()
        except Exception:
            return ""

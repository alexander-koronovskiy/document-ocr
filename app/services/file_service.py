"""File service for handling file uploads and processing."""

import os
import uuid
import shutil
from pathlib import Path
from typing import Optional, Dict, Any
from fastapi import UploadFile
from sqlalchemy.orm import Session
import logging

from app.config import settings
from app.models import Document, ProcessingTask
from app.schemas import FileUploadResponse, ContentType
from app.tasks.ocr_tasks import process_document_ocr
from app.tasks.audio_tasks import process_audio_transcription
from app.tasks.video_tasks import process_video_transcription

logger = logging.getLogger(__name__)


class FileService:
    """Service for file operations."""
    
    def __init__(self):
        self.upload_dir = Path(settings.upload_dir)
        self.upload_dir.mkdir(exist_ok=True)
    
    async def upload_file(
        self,
        db: Session,
        file: UploadFile,
        title: Optional[str] = None,
        author: Optional[str] = None,
        tags: Optional[str] = None
    ) -> FileUploadResponse:
        """Upload and process a file."""
        try:
            # Generate document ID
            doc_id = str(uuid.uuid4())
            
            # Determine content type
            content_type = self._determine_content_type(file.content_type, file.filename)
            
            # Create upload directory for this document
            doc_dir = self.upload_dir / doc_id
            doc_dir.mkdir(exist_ok=True)
            
            # Save file
            file_path = doc_dir / file.filename
            with open(file_path, "wb") as buffer:
                shutil.copyfileobj(file.file, buffer)
            
            # Get file size
            file_size = file_path.stat().st_size
            
            # Check file size limit
            if file_size > settings.max_file_size:
                raise ValueError(f"File size {file_size} exceeds limit {settings.max_file_size}")
            
            # Create document record
            document = Document(
                doc_id=doc_id,
                title=title or file.filename,
                author=author,
                content_type=content_type.value,
                source_path=str(file_path),
                file_size=file_size,
                processing_status="pending"
            )
            db.add(document)
            db.commit()
            
            # Create processing task
            task_type = self._get_task_type(content_type)
            task = ProcessingTask(
                task_id=str(uuid.uuid4()),
                doc_id=doc_id,
                task_type=task_type,
                status="pending",
                task_metadata={"filename": file.filename, "file_size": file_size}
            )
            db.add(task)
            db.commit()
            
            # Start processing task
            task_id = self._start_processing_task(content_type, doc_id, str(file_path))
            
            return FileUploadResponse(
                doc_id=doc_id,
                filename=file.filename,
                content_type=content_type,
                file_size=file_size,
                task_id=task_id,
                message="File uploaded successfully and processing started"
            )
            
        except Exception as e:
            logger.error(f"File upload failed: {e}")
            raise
    
    def _determine_content_type(self, mime_type: str, filename: str) -> ContentType:
        """Determine content type from file."""
        if not mime_type:
            mime_type = "application/octet-stream"
        
        # Check MIME type
        if mime_type.startswith("image/"):
            return ContentType.DOCUMENT
        elif mime_type == "application/pdf":
            return ContentType.DOCUMENT
        elif mime_type.startswith("audio/"):
            return ContentType.AUDIO
        elif mime_type.startswith("video/"):
            return ContentType.VIDEO
        else:
            # Check file extension
            ext = Path(filename).suffix.lower()
            if ext in ['.pdf', '.jpg', '.jpeg', '.png']:
                return ContentType.DOCUMENT
            elif ext in ['.mp3', '.wav', '.webm', '.m4a', '.aac', '.ogg']:
                return ContentType.AUDIO
            elif ext in ['.mp4', '.avi', '.mov', '.mkv']:
                return ContentType.VIDEO
            else:
                return ContentType.DOCUMENT
    
    def _get_task_type(self, content_type: ContentType) -> str:
        """Get task type for content type."""
        if content_type == ContentType.DOCUMENT:
            return "ocr"
        elif content_type == ContentType.AUDIO:
            return "transcribe"
        elif content_type == ContentType.VIDEO:
            return "transcribe"
        else:
            return "process"
    
    def _start_processing_task(self, content_type: ContentType, doc_id: str, file_path: str) -> str:
        """Start processing task based on content type."""
        if content_type == ContentType.DOCUMENT:
            task = process_document_ocr.delay(doc_id, file_path)
        elif content_type == ContentType.AUDIO:
            task = process_audio_transcription.delay(doc_id, file_path)
        elif content_type == ContentType.VIDEO:
            task = process_video_transcription.delay(doc_id, file_path)
        else:
            raise ValueError(f"Unsupported content type: {content_type}")
        
        return task.id
    
    def delete_file(self, doc_id: str) -> bool:
        """Delete file and directory."""
        try:
            doc_dir = self.upload_dir / doc_id
            if doc_dir.exists():
                shutil.rmtree(doc_dir)
            return True
        except Exception as e:
            logger.error(f"Failed to delete file {doc_id}: {e}")
            return False
    
    def get_file_path(self, doc_id: str) -> Optional[str]:
        """Get file path for document."""
        doc_dir = self.upload_dir / doc_id
        if doc_dir.exists():
            # Find the first file in the directory
            for file_path in doc_dir.iterdir():
                if file_path.is_file():
                    return str(file_path)
        return None


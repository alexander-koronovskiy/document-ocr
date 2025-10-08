"""Service for batch processing existing video/audio files."""

import os
import logging
from pathlib import Path
from typing import List, Dict, Any
from sqlalchemy.orm import Session
import uuid
from datetime import datetime

from app.models import Document, ProcessingTask
from app.schemas import ContentType
from app.tasks.audio_tasks import process_audio_transcription
from app.tasks.video_tasks import process_video_transcription

logger = logging.getLogger(__name__)


class BatchProcessingService:
    """Service for batch processing existing files."""
    
    def __init__(self, materials_dir: str = "video-audio-analytics"):
        self.materials_dir = Path(materials_dir)
        self.supported_audio_exts = {".webm", ".mp3", ".wav", ".m4a", ".aac", ".ogg", ".flac", ".opus"}
        self.supported_video_exts = {".mp4", ".mkv", ".mov", ".avi"}
    
    async def process_existing_materials(self, db: Session) -> Dict[str, Any]:
        """Process all existing materials in the video-audio-analytics directory."""
        results = {
            "audio_files": [],
            "video_files": [],
            "errors": [],
            "total_processed": 0
        }
        
        # Process audio files
        audio_files = self._find_audio_files()
        for audio_file in audio_files:
            try:
                result = await self._process_audio_file(db, audio_file)
                results["audio_files"].append(result)
                results["total_processed"] += 1
            except Exception as e:
                error_msg = f"Failed to process audio {audio_file}: {e}"
                logger.error(error_msg)
                results["errors"].append(error_msg)
        
        # Process video files
        video_files = self._find_video_files()
        for video_file in video_files:
            try:
                result = await self._process_video_file(db, video_file)
                results["video_files"].append(result)
                results["total_processed"] += 1
            except Exception as e:
                error_msg = f"Failed to process video {video_file}: {e}"
                logger.error(error_msg)
                results["errors"].append(error_msg)
        
        return results
    
    def _find_audio_files(self) -> List[Path]:
        """Find all audio files in materials directory."""
        audio_files = []
        for ext in self.supported_audio_exts:
            audio_files.extend(self.materials_dir.rglob(f"*{ext}"))
        return audio_files
    
    def _find_video_files(self) -> List[Path]:
        """Find all video files in materials directory."""
        video_files = []
        for ext in self.supported_video_exts:
            video_files.extend(self.materials_dir.rglob(f"*{ext}"))
        return video_files
    
    async def _process_audio_file(self, db: Session, file_path: Path) -> Dict[str, Any]:
        """Process single audio file."""
        # Create document record
        doc_id = str(uuid.uuid4())
        document = Document(
            doc_id=doc_id,
            title=file_path.stem,
            content_type=ContentType.AUDIO.value,
            source_path=str(file_path),
            file_size=file_path.stat().st_size,
            processing_status="pending"
        )
        db.add(document)
        db.commit()
        
        # Create processing task
        task = ProcessingTask(
            task_id=str(uuid.uuid4()),
            doc_id=doc_id,
            task_type="transcribe",
            status="pending",
            task_metadata={"filename": file_path.name, "source": "batch_processing"}
        )
        db.add(task)
        db.commit()
        
        # Start processing
        task_id = process_audio_transcription.delay(doc_id, str(file_path))
        
        return {
            "doc_id": doc_id,
            "file_path": str(file_path),
            "task_id": task_id.id,
            "status": "queued"
        }
    
    async def _process_video_file(self, db: Session, file_path: Path) -> Dict[str, Any]:
        """Process single video file."""
        # Create document record
        doc_id = str(uuid.uuid4())
        document = Document(
            doc_id=doc_id,
            title=file_path.stem,
            content_type=ContentType.VIDEO.value,
            source_path=str(file_path),
            file_size=file_path.stat().st_size,
            processing_status="pending"
        )
        db.add(document)
        db.commit()
        
        # Create processing task
        task = ProcessingTask(
            task_id=str(uuid.uuid4()),
            doc_id=doc_id,
            task_type="transcribe",
            status="pending",
            task_metadata={"filename": file_path.name, "source": "batch_processing"}
        )
        db.add(task)
        db.commit()
        
        # Start processing
        task_id = process_video_transcription.delay(doc_id, str(file_path))
        
        return {
            "doc_id": doc_id,
            "file_path": str(file_path),
            "task_id": task_id.id,
            "status": "queued"
        }
    
    async def import_processed_materials(self, db: Session) -> Dict[str, Any]:
        """Import already processed materials from video-audio-analytics output files."""
        results = {
            "imported_audio": 0,
            "imported_video": 0,
            "imported_questions": 0,
            "errors": []
        }
        
        try:
            # Import from audio_materials
            audio_file = self.materials_dir / "audio_materials"
            if audio_file.exists():
                imported = await self._import_audio_materials(db, audio_file)
                results["imported_audio"] = imported
            
            # Import from video_materials.txt
            video_file = self.materials_dir / "video_materials.txt"
            if video_file.exists():
                imported = await self._import_video_materials(db, video_file)
                results["imported_video"] = imported
            
            # Import from materials_by_structure
            structure_file = self.materials_dir / "materials_by_structure"
            if structure_file.exists():
                imported = await self._import_structured_materials(db, structure_file)
                results["imported_questions"] = imported
                
        except Exception as e:
            error_msg = f"Failed to import processed materials: {e}"
            logger.error(error_msg)
            results["errors"].append(error_msg)
        
        return results
    
    async def _import_audio_materials(self, db: Session, file_path: Path) -> int:
        """Import audio materials from processed file."""
        # Implementation for importing audio materials
        # This would parse the audio_materials file and create database records
        return 0
    
    async def _import_video_materials(self, db: Session, file_path: Path) -> int:
        """Import video materials from processed file."""
        # Implementation for importing video materials
        # This would parse the video_materials.txt file and create database records
        return 0
    
    async def _import_structured_materials(self, db: Session, file_path: Path) -> int:
        """Import structured materials from processed file."""
        # Implementation for importing structured materials
        # This would parse the materials_by_structure file and create database records
        return 0


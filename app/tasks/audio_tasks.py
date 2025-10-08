"""Audio processing tasks."""

from celery import current_task
from sqlalchemy.orm import Session
import logging
import os
from pathlib import Path
from typing import Dict, Any, List

from app.celery import celery_app
from app.database import SessionLocal
from app.models import Document, AudioSegment, ProcessingTask
from app.services.ml_service import MLService

logger = logging.getLogger(__name__)
ml_service = MLService()


@celery_app.task(bind=True, name="process_audio_transcription")
def process_audio_transcription(self, doc_id: str, file_path: str) -> Dict[str, Any]:
    """Process audio file with transcription."""
    db = SessionLocal()
    try:
        # Update task status
        task_id = self.request.id
        task = db.query(ProcessingTask).filter(ProcessingTask.task_id == task_id).first()
        if task:
            task.status = "running"
            task.started_at = db.func.now()
            db.commit()
        
        # Get document
        document = db.query(Document).filter(Document.doc_id == doc_id).first()
        if not document:
            raise ValueError(f"Document {doc_id} not found")
        
        # Update progress
        current_task.update_state(state="PROGRESS", meta={"progress": 10})
        
        # Process audio with transcription
        logger.info(f"Starting audio transcription for document {doc_id}")
        
        # Check if file exists
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")
        
        # Process with faster-whisper
        segments_data = ml_service.process_audio_transcription(file_path)
        
        # Update progress
        current_task.update_state(state="PROGRESS", meta={"progress": 70})
        
        # Save segments to database
        for segment_data in segments_data:
            segment = AudioSegment(
                doc_id=doc_id,
                start_time=segment_data["start_time"],
                end_time=segment_data["end_time"],
                text=segment_data["text"],
                tsv=segment_data["tsv"],
                confidence=segment_data["confidence"],
                processing_time=segment_data["processing_time"]
            )
            db.add(segment)
        
        # Update document status
        document.processing_status = "completed"
        db.commit()
        
        # Update task status
        if task:
            task.status = "completed"
            task.completed_at = db.func.now()
            task.progress = 100
            db.commit()
        
        logger.info(f"Audio transcription completed for document {doc_id}")
        
        return {
            "status": "completed",
            "doc_id": doc_id,
            "segments_processed": len(segments_data),
            "message": "Audio processed successfully"
        }
        
    except Exception as e:
        logger.error(f"Audio transcription failed for document {doc_id}: {e}")
        
        # Update document status
        if document:
            document.processing_status = "failed"
            document.error_message = str(e)
            db.commit()
        
        # Update task status
        if task:
            task.status = "failed"
            task.error_message = str(e)
            db.commit()
        
        raise self.retry(exc=e, countdown=60, max_retries=3)
    
    finally:
        db.close()


@celery_app.task(bind=True, name="process_audio_batch")
def process_audio_batch(self, file_paths: List[str]) -> Dict[str, Any]:
    """Process multiple audio files in batch."""
    db = SessionLocal()
    try:
        results = []
        
        for i, file_path in enumerate(file_paths):
            # Update progress
            progress = int((i / len(file_paths)) * 100)
            current_task.update_state(
                state="PROGRESS", 
                meta={"progress": progress, "current_file": file_path}
            )
            
            try:
                # Process single audio file
                result = ml_service.process_audio_transcription(file_path)
                results.append({
                    "file_path": file_path,
                    "status": "completed",
                    "segments": len(result)
                })
                
            except Exception as e:
                logger.error(f"Failed to process audio file {file_path}: {e}")
                results.append({
                    "file_path": file_path,
                    "status": "failed",
                    "error": str(e)
                })
        
        return {
            "status": "completed",
            "total_files": len(file_paths),
            "successful": len([r for r in results if r["status"] == "completed"]),
            "failed": len([r for r in results if r["status"] == "failed"]),
            "results": results
        }
        
    except Exception as e:
        logger.error(f"Batch audio processing failed: {e}")
        raise self.retry(exc=e, countdown=60, max_retries=3)
    
    finally:
        db.close()


"""Video processing tasks."""

from celery import current_task
from sqlalchemy.orm import Session
import logging
import os
from pathlib import Path
from typing import Dict, Any, List

from app.celery import celery_app
from app.database import SessionLocal
from app.models import Document, VideoSegment, ProcessingTask
from app.services.ml_service import MLService

logger = logging.getLogger(__name__)
ml_service = MLService()


@celery_app.task(bind=True, name="process_video_transcription")
def process_video_transcription(self, doc_id: str, file_path: str) -> Dict[str, Any]:
    """Process video file with transcription and question detection."""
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
        
        # Process video with transcription
        logger.info(f"Starting video transcription for document {doc_id}")
        
        # Check if file exists
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")
        
        # Process with faster-whisper
        segments_data = ml_service.process_video_transcription(file_path)
        
        # Update progress
        current_task.update_state(state="PROGRESS", meta={"progress": 70})
        
        # Save segments to database
        for segment_data in segments_data:
            segment = VideoSegment(
                doc_id=doc_id,
                start_time=segment_data["start_time"],
                end_time=segment_data["end_time"],
                text=segment_data["text"],
                tsv=segment_data["tsv"],
                is_question=segment_data["is_question"],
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
        
        logger.info(f"Video transcription completed for document {doc_id}")
        
        return {
            "status": "completed",
            "doc_id": doc_id,
            "segments_processed": len(segments_data),
            "questions_found": len([s for s in segments_data if s["is_question"]]),
            "message": "Video processed successfully"
        }
        
    except Exception as e:
        logger.error(f"Video transcription failed for document {doc_id}: {e}")
        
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


@celery_app.task(bind=True, name="extract_video_questions")
def extract_video_questions(self, doc_id: str, file_path: str) -> Dict[str, Any]:
    """Extract questions and tasks from video content."""
    db = SessionLocal()
    try:
        # Update task status
        task_id = self.request.id
        task = db.query(ProcessingTask).filter(ProcessingTask.task_id == task_id).first()
        if task:
            task.status = "running"
            task.started_at = db.func.now()
            db.commit()
        
        # Process video for question extraction
        logger.info(f"Starting question extraction for video {file_path}")
        
        # Check if file exists
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")
        
        # Extract questions using ML service
        questions_data = ml_service.extract_video_questions(file_path)
        
        # Update progress
        current_task.update_state(state="PROGRESS", meta={"progress": 70})
        
        # Save question segments to database
        for question_data in questions_data:
            segment = VideoSegment(
                doc_id=doc_id,
                start_time=question_data["start_time"],
                end_time=question_data["end_time"],
                text=question_data["text"],
                tsv=question_data["tsv"],
                is_question=True,
                confidence=question_data["confidence"],
                processing_time=question_data["processing_time"]
            )
            db.add(segment)
        
        db.commit()
        
        # Update task status
        if task:
            task.status = "completed"
            task.completed_at = db.func.now()
            task.progress = 100
            db.commit()
        
        logger.info(f"Question extraction completed for video {file_path}")
        
        return {
            "status": "completed",
            "doc_id": doc_id,
            "questions_found": len(questions_data),
            "message": "Questions extracted successfully"
        }
        
    except Exception as e:
        logger.error(f"Question extraction failed for video {file_path}: {e}")
        
        # Update task status
        if task:
            task.status = "failed"
            task.error_message = str(e)
            db.commit()
        
        raise self.retry(exc=e, countdown=60, max_retries=3)
    
    finally:
        db.close()


@celery_app.task(bind=True, name="process_video_batch")
def process_video_batch(self, file_paths: List[str]) -> Dict[str, Any]:
    """Process multiple video files in batch."""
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
                # Process single video file
                result = ml_service.process_video_transcription(file_path)
                results.append({
                    "file_path": file_path,
                    "status": "completed",
                    "segments": len(result),
                    "questions": len([s for s in result if s["is_question"]])
                })
                
            except Exception as e:
                logger.error(f"Failed to process video file {file_path}: {e}")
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
        logger.error(f"Batch video processing failed: {e}")
        raise self.retry(exc=e, countdown=60, max_retries=3)
    
    finally:
        db.close()


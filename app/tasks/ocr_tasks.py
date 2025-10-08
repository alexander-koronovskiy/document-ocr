"""OCR processing tasks."""

from celery import current_task
from sqlalchemy.orm import Session
import logging
import os
from pathlib import Path
from typing import Dict, Any

from app.celery import celery_app
from app.database import SessionLocal
from app.models import Document, Page, ProcessingTask
from app.services.ml_service import MLService

logger = logging.getLogger(__name__)
ml_service = MLService()


@celery_app.task(bind=True, name="process_document_ocr")
def process_document_ocr(self, doc_id: str, file_path: str) -> Dict[str, Any]:
    """Process document with OCR."""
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
        
        # Process document with OCR
        logger.info(f"Starting OCR processing for document {doc_id}")
        
        # Check if file exists
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")
        
        # Process with OCR
        pages_data = ml_service.process_document_ocr(file_path)
        
        # Update progress
        current_task.update_state(state="PROGRESS", meta={"progress": 70})
        
        # Save pages to database
        for page_data in pages_data:
            page = Page(
                doc_id=doc_id,
                page_no=page_data["page_no"],
                text=page_data["text"],
                tsv=page_data["tsv"],
                ocr_meta=page_data["metadata"],
                content_type="document",
                processing_time=page_data["processing_time"]
            )
            db.add(page)
        
        # Update document status
        document.processing_status = "completed"
        db.commit()
        
        # Update task status
        if task:
            task.status = "completed"
            task.completed_at = db.func.now()
            task.progress = 100
            db.commit()
        
        logger.info(f"OCR processing completed for document {doc_id}")
        
        return {
            "status": "completed",
            "doc_id": doc_id,
            "pages_processed": len(pages_data),
            "message": "Document processed successfully"
        }
        
    except Exception as e:
        logger.error(f"OCR processing failed for document {doc_id}: {e}")
        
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


@celery_app.task(bind=True, name="process_image_ocr")
def process_image_ocr(self, doc_id: str, image_path: str) -> Dict[str, Any]:
    """Process single image with OCR."""
    db = SessionLocal()
    try:
        # Update task status
        task_id = self.request.id
        task = db.query(ProcessingTask).filter(ProcessingTask.task_id == task_id).first()
        if task:
            task.status = "running"
            task.started_at = db.func.now()
            db.commit()
        
        # Process image with OCR
        logger.info(f"Starting OCR processing for image {image_path}")
        
        # Check if file exists
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"File not found: {image_path}")
        
        # Process with OCR
        page_data = ml_service.process_image_ocr(image_path)
        
        # Save page to database
        page = Page(
            doc_id=doc_id,
            page_no=1,
            text=page_data["text"],
            tsv=page_data["tsv"],
            ocr_meta=page_data["metadata"],
            content_type="document",
            processing_time=page_data["processing_time"]
        )
        db.add(page)
        db.commit()
        
        # Update task status
        if task:
            task.status = "completed"
            task.completed_at = db.func.now()
            task.progress = 100
            db.commit()
        
        logger.info(f"OCR processing completed for image {image_path}")
        
        return {
            "status": "completed",
            "doc_id": doc_id,
            "text_length": len(page_data["text"]),
            "message": "Image processed successfully"
        }
        
    except Exception as e:
        logger.error(f"OCR processing failed for image {image_path}: {e}")
        
        # Update task status
        if task:
            task.status = "failed"
            task.error_message = str(e)
            db.commit()
        
        raise self.retry(exc=e, countdown=60, max_retries=3)
    
    finally:
        db.close()


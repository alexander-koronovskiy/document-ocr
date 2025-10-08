"""Document service for managing documents."""

from sqlalchemy.orm import Session
from sqlalchemy import func, desc
from typing import List, Optional
import uuid
from datetime import datetime

from app.models import Document, Page, AudioSegment, VideoSegment, ProcessingTask
from app.schemas import DocumentCreate, DocumentUpdate, DocumentResponse, StatisticsResponse


class DocumentService:
    """Service for document operations."""
    
    async def create_document(
        self, 
        db: Session, 
        document_data: DocumentCreate
    ) -> DocumentResponse:
        """Create a new document."""
        doc_id = str(uuid.uuid4())
        
        document = Document(
            doc_id=doc_id,
            title=document_data.title,
            author=document_data.author,
            tags=document_data.tags,
            lang=document_data.lang,
            content_type=document_data.content_type.value,
            source_path=document_data.source_path,
            processing_status="pending"
        )
        
        db.add(document)
        db.commit()
        db.refresh(document)
        
        return DocumentResponse.from_orm(document)
    
    async def get_document(
        self, 
        db: Session, 
        doc_id: str
    ) -> Optional[DocumentResponse]:
        """Get document by ID."""
        document = db.query(Document).filter(Document.doc_id == doc_id).first()
        if document:
            return DocumentResponse.from_orm(document)
        return None
    
    async def update_document(
        self, 
        db: Session, 
        doc_id: str, 
        document_update: DocumentUpdate
    ) -> Optional[DocumentResponse]:
        """Update document metadata."""
        document = db.query(Document).filter(Document.doc_id == doc_id).first()
        if not document:
            return None
        
        update_data = document_update.dict(exclude_unset=True)
        for field, value in update_data.items():
            setattr(document, field, value)
        
        document.updated_at = datetime.utcnow()
        db.commit()
        db.refresh(document)
        
        return DocumentResponse.from_orm(document)
    
    async def delete_document(
        self, 
        db: Session, 
        doc_id: str
    ) -> bool:
        """Delete document and all related data."""
        document = db.query(Document).filter(Document.doc_id == doc_id).first()
        if not document:
            return False
        
        db.delete(document)
        db.commit()
        return True
    
    async def list_documents(
        self, 
        db: Session, 
        skip: int = 0, 
        limit: int = 20,
        content_type: Optional[str] = None
    ) -> List[DocumentResponse]:
        """List documents with pagination and filtering."""
        query = db.query(Document)
        
        if content_type:
            query = query.filter(Document.content_type == content_type)
        
        documents = query.offset(skip).limit(limit).all()
        return [DocumentResponse.from_orm(doc) for doc in documents]
    
    async def get_statistics(self, db: Session) -> StatisticsResponse:
        """Get system statistics."""
        # Total documents
        total_documents = db.query(Document).count()
        
        # Documents by type
        documents_by_type = {}
        for content_type in ["document", "audio", "video", "telegram"]:
            count = db.query(Document).filter(
                Document.content_type == content_type
            ).count()
            documents_by_type[content_type] = count
        
        # Total pages
        total_pages = db.query(Page).count()
        
        # Total audio segments
        total_audio_segments = db.query(AudioSegment).count()
        
        # Total video segments
        total_video_segments = db.query(VideoSegment).count()
        
        # Processing tasks by status
        processing_tasks = {}
        for status in ["pending", "running", "completed", "failed"]:
            count = db.query(ProcessingTask).filter(
                ProcessingTask.status == status
            ).count()
            processing_tasks[status] = count
        
        return StatisticsResponse(
            total_documents=total_documents,
            documents_by_type=documents_by_type,
            total_pages=total_pages,
            total_audio_segments=total_audio_segments,
            total_video_segments=total_video_segments,
            processing_tasks=processing_tasks,
            last_updated=datetime.utcnow()
        )


"""FastAPI application main module."""

from fastapi import FastAPI, Depends, HTTPException, UploadFile, File, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy.orm import Session
from typing import List, Optional
import logging
import time
from datetime import datetime

from app.config import settings
from app.database import get_db, init_db
from app.schemas import (
    DocumentResponse, DocumentCreate, DocumentUpdate, SearchRequest, SearchResponse,
    TaskResponse, FileUploadResponse, HealthResponse, ErrorResponse, StatisticsResponse
)
from app.services.document_service import DocumentService
from app.services.search_service import SearchService
from app.services.task_service import TaskService
from app.services.file_service import FileService
from app.services.health_service import HealthService
from app.services.batch_processing_service import BatchProcessingService

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Create FastAPI app
app = FastAPI(
    title=settings.api_title,
    version=settings.api_version,
    description=settings.api_description,
    docs_url="/docs",
    redoc_url="/redoc"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure properly for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize services
document_service = DocumentService()
search_service = SearchService()
task_service = TaskService()
file_service = FileService()
health_service = HealthService()
batch_processing_service = BatchProcessingService()


@app.on_event("startup")
async def startup_event():
    """Initialize application on startup."""
    logger.info("Starting Document Search API...")
    try:
        init_db()
        logger.info("Database initialized successfully")
    except Exception as e:
        logger.error(f"Failed to initialize database: {e}")
        raise


@app.get("/", response_model=dict)
async def root():
    """Root endpoint."""
    return {
        "message": "Document Search API",
        "version": settings.api_version,
        "docs": "/docs"
    }


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    return await health_service.check_health()


@app.get("/statistics", response_model=StatisticsResponse)
async def get_statistics(db: Session = Depends(get_db)):
    """Get system statistics."""
    return await document_service.get_statistics(db)


# Document endpoints
@app.post("/documents", response_model=DocumentResponse)
async def create_document(
    document: DocumentCreate,
    db: Session = Depends(get_db)
):
    """Create a new document record."""
    return await document_service.create_document(db, document)


@app.get("/documents/{doc_id}", response_model=DocumentResponse)
async def get_document(
    doc_id: str,
    db: Session = Depends(get_db)
):
    """Get document by ID."""
    document = await document_service.get_document(db, doc_id)
    if not document:
        raise HTTPException(status_code=404, detail="Document not found")
    return document


@app.put("/documents/{doc_id}", response_model=DocumentResponse)
async def update_document(
    doc_id: str,
    document_update: DocumentUpdate,
    db: Session = Depends(get_db)
):
    """Update document metadata."""
    document = await document_service.update_document(db, doc_id, document_update)
    if not document:
        raise HTTPException(status_code=404, detail="Document not found")
    return document


@app.delete("/documents/{doc_id}")
async def delete_document(
    doc_id: str,
    db: Session = Depends(get_db)
):
    """Delete document and all related data."""
    success = await document_service.delete_document(db, doc_id)
    if not success:
        raise HTTPException(status_code=404, detail="Document not found")
    return {"message": "Document deleted successfully"}


@app.get("/documents", response_model=List[DocumentResponse])
async def list_documents(
    skip: int = Query(0, ge=0),
    limit: int = Query(20, ge=1, le=100),
    content_type: Optional[str] = None,
    db: Session = Depends(get_db)
):
    """List documents with pagination and filtering."""
    return await document_service.list_documents(db, skip, limit, content_type)


# File upload endpoints
@app.post("/upload", response_model=FileUploadResponse)
async def upload_file(
    file: UploadFile = File(...),
    title: Optional[str] = None,
    author: Optional[str] = None,
    tags: Optional[str] = None,
    db: Session = Depends(get_db)
):
    """Upload and process a file."""
    try:
        result = await file_service.upload_file(
            db, file, title, author, tags
        )
        return result
    except Exception as e:
        logger.error(f"File upload error: {e}")
        raise HTTPException(status_code=400, detail=str(e))


# Search endpoints
@app.post("/search", response_model=SearchResponse)
async def search_documents(
    search_request: SearchRequest,
    db: Session = Depends(get_db)
):
    """Search documents across all content types."""
    start_time = time.time()
    
    try:
        results, total = await search_service.search(
            db, search_request
        )
        
        processing_time = time.time() - start_time
        
        return SearchResponse(
            results=results,
            total=total,
            query=search_request.query,
            processing_time=processing_time
        )
    except Exception as e:
        logger.error(f"Search error: {e}")
        raise HTTPException(status_code=500, detail="Search failed")


@app.get("/search/suggest")
async def search_suggestions(
    q: str = Query(..., min_length=1),
    limit: int = Query(10, ge=1, le=50),
    db: Session = Depends(get_db)
):
    """Get search suggestions."""
    suggestions = await search_service.get_suggestions(db, q, limit)
    return {"suggestions": suggestions}


# Task endpoints
@app.get("/tasks/{task_id}", response_model=TaskResponse)
async def get_task(
    task_id: str,
    db: Session = Depends(get_db)
):
    """Get task status by ID."""
    task = await task_service.get_task(db, task_id)
    if not task:
        raise HTTPException(status_code=404, detail="Task not found")
    return task


@app.get("/tasks", response_model=List[TaskResponse])
async def list_tasks(
    skip: int = Query(0, ge=0),
    limit: int = Query(20, ge=1, le=100),
    status: Optional[str] = None,
    db: Session = Depends(get_db)
):
    """List tasks with pagination and filtering."""
    return await task_service.list_tasks(db, skip, limit, status)


# Batch processing endpoints
@app.post("/batch/process-materials")
async def process_existing_materials(db: Session = Depends(get_db)):
    """Process all existing materials in video-audio-analytics directory."""
    try:
        results = await batch_processing_service.process_existing_materials(db)
        return {
            "message": "Batch processing started",
            "results": results
        }
    except Exception as e:
        logger.error(f"Batch processing failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/batch/import-processed")
async def import_processed_materials(db: Session = Depends(get_db)):
    """Import already processed materials from video-audio-analytics output files."""
    try:
        results = await batch_processing_service.import_processed_materials(db)
        return {
            "message": "Processed materials imported",
            "results": results
        }
    except Exception as e:
        logger.error(f"Import failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# Error handlers
@app.exception_handler(404)
async def not_found_handler(request, exc):
    """Handle 404 errors."""
    return JSONResponse(
        status_code=404,
        content=ErrorResponse(
            error="Not Found",
            detail="The requested resource was not found",
            timestamp=datetime.now()
        ).dict()
    )


@app.exception_handler(500)
async def internal_error_handler(request, exc):
    """Handle 500 errors."""
    logger.error(f"Internal server error: {exc}")
    return JSONResponse(
        status_code=500,
        content=ErrorResponse(
            error="Internal Server Error",
            detail="An internal server error occurred",
            timestamp=datetime.now()
        ).dict()
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

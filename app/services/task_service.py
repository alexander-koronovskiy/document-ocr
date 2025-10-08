"""Task service for managing processing tasks."""

from sqlalchemy.orm import Session
from sqlalchemy import desc
from typing import List, Optional
from datetime import datetime, timedelta

from app.models import ProcessingTask
from app.schemas import TaskResponse


class TaskService:
    """Service for task operations."""
    
    async def get_task(self, db: Session, task_id: str) -> Optional[TaskResponse]:
        """Get task by ID."""
        task = db.query(ProcessingTask).filter(ProcessingTask.task_id == task_id).first()
        if task:
            return TaskResponse.from_orm(task)
        return None
    
    async def list_tasks(
        self, 
        db: Session, 
        skip: int = 0, 
        limit: int = 20,
        status: Optional[str] = None
    ) -> List[TaskResponse]:
        """List tasks with pagination and filtering."""
        query = db.query(ProcessingTask)
        
        if status:
            query = query.filter(ProcessingTask.status == status)
        
        tasks = query.order_by(desc(ProcessingTask.created_at)).offset(skip).limit(limit).all()
        return [TaskResponse.from_orm(task) for task in tasks]
    
    async def update_task_status(
        self,
        db: Session,
        task_id: str,
        status: str,
        progress: Optional[int] = None,
        error_message: Optional[str] = None
    ) -> bool:
        """Update task status."""
        task = db.query(ProcessingTask).filter(ProcessingTask.task_id == task_id).first()
        if not task:
            return False
        
        task.status = status
        
        if progress is not None:
            task.progress = progress
        
        if error_message:
            task.error_message = error_message
        
        if status == "running" and not task.started_at:
            task.started_at = datetime.utcnow()
        elif status in ["completed", "failed"]:
            task.completed_at = datetime.utcnow()
        
        db.commit()
        return True
    
    async def get_tasks_by_document(
        self, 
        db: Session, 
        doc_id: str
    ) -> List[TaskResponse]:
        """Get all tasks for a document."""
        tasks = db.query(ProcessingTask).filter(
            ProcessingTask.doc_id == doc_id
        ).order_by(desc(ProcessingTask.created_at)).all()
        
        return [TaskResponse.from_orm(task) for task in tasks]
    
    async def get_running_tasks(self, db: Session) -> List[TaskResponse]:
        """Get all running tasks."""
        tasks = db.query(ProcessingTask).filter(
            ProcessingTask.status == "running"
        ).all()
        
        return [TaskResponse.from_orm(task) for task in tasks]
    
    async def cleanup_old_tasks(self, db: Session, days: int = 30) -> int:
        """Clean up old completed tasks."""
        cutoff_date = datetime.utcnow() - timedelta(days=days)
        
        deleted_count = db.query(ProcessingTask).filter(
            ProcessingTask.status.in_(["completed", "failed"]),
            ProcessingTask.completed_at < cutoff_date
        ).delete()
        
        db.commit()
        return deleted_count

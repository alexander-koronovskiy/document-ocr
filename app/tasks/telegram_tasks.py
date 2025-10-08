"""Telegram processing tasks."""

from celery import current_task
from sqlalchemy.orm import Session
import logging
import requests
from bs4 import BeautifulSoup
from typing import Dict, Any, List
import time

from app.celery import celery_app
from app.database import SessionLocal
from app.models import Document, ProcessingTask

logger = logging.getLogger(__name__)


@celery_app.task(bind=True, name="process_telegram_content")
def process_telegram_content(self, doc_id: str, url: str) -> Dict[str, Any]:
    """Process Telegram content from URL."""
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
        
        # Fetch Telegram content
        logger.info(f"Starting Telegram content processing for {url}")
        
        content_data = _fetch_telegram_content(url)
        
        # Update progress
        current_task.update_state(state="PROGRESS", meta={"progress": 70})
        
        # Process content (simplified - in production you'd save to database)
        processed_content = _process_telegram_content(content_data)
        
        # Update document status
        document.processing_status = "completed"
        db.commit()
        
        # Update task status
        if task:
            task.status = "completed"
            task.completed_at = db.func.now()
            task.progress = 100
            db.commit()
        
        logger.info(f"Telegram content processing completed for {url}")
        
        return {
            "status": "completed",
            "doc_id": doc_id,
            "url": url,
            "content_length": len(processed_content.get("text", "")),
            "message": "Telegram content processed successfully"
        }
        
    except Exception as e:
        logger.error(f"Telegram content processing failed for {url}: {e}")
        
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


def _fetch_telegram_content(url: str) -> Dict[str, Any]:
    """Fetch content from Telegram URL."""
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
    }
    
    try:
        # Try direct request first
        response = requests.get(url, headers=headers, timeout=20)
        if response.status_code == 200:
            return _parse_telegram_content(response.text, url)
    except Exception as e:
        logger.warning(f"Direct request failed: {e}")
    
    try:
        # Try with reader proxy
        proxy_url = f"https://r.jina.ai/http://{url.replace('https://', '').replace('http://', '')}"
        response = requests.get(proxy_url, headers=headers, timeout=25)
        if response.status_code == 200:
            return {
                "title": url,
                "text": response.text.strip(),
                "url": url
            }
    except Exception as e:
        logger.warning(f"Proxy request failed: {e}")
    
    raise Exception("Failed to fetch Telegram content")


def _parse_telegram_content(html: str, url: str) -> Dict[str, Any]:
    """Parse Telegram content from HTML."""
    soup = BeautifulSoup(html, "html.parser")
    
    # Extract title
    title = ""
    if soup.title:
        title = soup.title.text.strip()
    
    # Extract description
    description = ""
    og_desc = soup.find("meta", attrs={"property": "og:description"})
    if og_desc and og_desc.get("content"):
        description = og_desc["content"].strip()
    
    # Extract text content
    for tag in soup(["script", "style", "noscript"]):
        tag.extract()
    
    body_text = soup.get_text("\n")
    body_text = "\n".join(line.strip() for line in body_text.split("\n") if line.strip())
    
    return {
        "title": title,
        "text": description or body_text,
        "url": url
    }


def _process_telegram_content(content_data: Dict[str, Any]) -> Dict[str, Any]:
    """Process Telegram content for indexing."""
    # This is a simplified implementation
    # In production, you'd create proper database records
    
    return {
        "title": content_data.get("title", ""),
        "text": content_data.get("text", ""),
        "url": content_data.get("url", ""),
        "processed_at": time.time()
    }


"""Celery configuration and task definitions."""

from celery import Celery
from celery.signals import worker_ready
import logging

from app.config import settings

logger = logging.getLogger(__name__)

# Create Celery app
celery_app = Celery(
    "document_search",
    broker=settings.redis_url,
    backend=settings.redis_url,
    include=[
        "app.tasks.ocr_tasks",
        "app.tasks.audio_tasks", 
        "app.tasks.video_tasks",
        "app.tasks.telegram_tasks"
    ]
)

# Configure Celery
celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
    enable_utc=True,
    task_track_started=True,
    task_time_limit=settings.task_timeout,
    task_soft_time_limit=settings.task_timeout - 60,
    worker_prefetch_multiplier=1,
    task_acks_late=True,
    worker_disable_rate_limits=False,
    task_reject_on_worker_lost=True,
    result_expires=3600,  # 1 hour
    task_routes={
        "app.tasks.ocr_tasks.*": {"queue": "ocr"},
        "app.tasks.audio_tasks.*": {"queue": "audio"},
        "app.tasks.video_tasks.*": {"queue": "video"},
        "app.tasks.telegram_tasks.*": {"queue": "telegram"},
    },
    task_default_queue="default",
    task_queues={
        "default": {"exchange": "default", "routing_key": "default"},
        "ocr": {"exchange": "ocr", "routing_key": "ocr"},
        "audio": {"exchange": "audio", "routing_key": "audio"},
        "video": {"exchange": "video", "routing_key": "video"},
        "telegram": {"exchange": "telegram", "routing_key": "telegram"},
    }
)


@worker_ready.connect
def worker_ready_handler(sender=None, **kwargs):
    """Handler for when worker is ready."""
    logger.info("Celery worker is ready")


# Import tasks to register them
from app.tasks import ocr_tasks, audio_tasks, video_tasks, telegram_tasks


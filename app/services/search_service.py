"""Search service for full-text search across all content types."""

from sqlalchemy.orm import Session
from sqlalchemy import text, func, or_, and_
from typing import List, Tuple
import re

from app.models import Document, Page, AudioSegment, VideoSegment
from app.schemas import SearchRequest, SearchResult


class SearchService:
    """Service for search operations."""
    
    async def search(
        self, 
        db: Session, 
        search_request: SearchRequest
    ) -> Tuple[List[SearchResult], int]:
        """Search across all content types."""
        # Build search query
        search_query = self._build_search_query(search_request)
        
        # Execute search
        results = db.execute(search_query).fetchall()
        
        # Convert to SearchResult objects
        search_results = []
        for row in results:
            search_results.append(SearchResult(
                doc_id=row.doc_id,
                title=row.title,
                author=row.author,
                content_type=row.content_type,
                created_at=row.created_at,
                relevance_score=float(row.relevance_score or 0.0),
                highlighted_text=row.highlighted_text,
                source_info=row.source_info
            ))
        
        # Get total count
        total_query = self._build_count_query(search_request)
        total = db.execute(total_query).scalar()
        
        return search_results, total
    
    def _build_search_query(self, search_request: SearchRequest):
        """Build the main search query."""
        # Base query joining all content types
        base_query = text("""
            SELECT DISTINCT
                d.doc_id,
                d.title,
                d.author,
                d.content_type,
                d.created_at,
                COALESCE(
                    ts_rank(p.tsv, plainto_tsquery('russian', :query)) +
                    ts_rank(a.tsv, plainto_tsquery('russian', :query)) +
                    ts_rank(v.tsv, plainto_tsquery('russian', :query)),
                    0
                ) as relevance_score,
                CASE 
                    WHEN p.text IS NOT NULL THEN 
                        ts_headline('russian', p.text, plainto_tsquery('russian', :query), 
                                   'MaxWords=50, MinWords=10, ShortWord=3')
                    WHEN a.text IS NOT NULL THEN 
                        ts_headline('russian', a.text, plainto_tsquery('russian', :query), 
                                   'MaxWords=50, MinWords=10, ShortWord=3')
                    WHEN v.text IS NOT NULL THEN 
                        ts_headline('russian', v.text, plainto_tsquery('russian', :query), 
                                   'MaxWords=50, MinWords=10, ShortWord=3')
                END as highlighted_text,
                CASE 
                    WHEN p.page_no IS NOT NULL THEN json_build_object('page', p.page_no, 'type', 'page')
                    WHEN a.start_time IS NOT NULL THEN json_build_object('start_time', a.start_time, 'end_time', a.end_time, 'type', 'audio')
                    WHEN v.start_time IS NOT NULL THEN json_build_object('start_time', v.start_time, 'end_time', v.end_time, 'is_question', v.is_question, 'type', 'video')
                END as source_info
            FROM documents d
            LEFT JOIN pages p ON d.doc_id = p.doc_id
            LEFT JOIN audio_segments a ON d.doc_id = a.doc_id
            LEFT JOIN video_segments v ON d.doc_id = v.doc_id
            WHERE (
                (p.tsv @@ plainto_tsquery('russian', :query)) OR
                (a.tsv @@ plainto_tsquery('russian', :query)) OR
                (v.tsv @@ plainto_tsquery('russian', :query))
            )
        """)
        
        # Add filters
        filters = []
        params = {"query": search_request.query}
        
        if search_request.content_type:
            filters.append("d.content_type = :content_type")
            params["content_type"] = search_request.content_type.value
        
        if search_request.author:
            filters.append("d.author ILIKE :author")
            params["author"] = f"%{search_request.author}%"
        
        if search_request.date_from:
            filters.append("d.created_at >= :date_from")
            params["date_from"] = search_request.date_from
        
        if search_request.date_to:
            filters.append("d.created_at <= :date_to")
            params["date_to"] = search_request.date_to
        
        if search_request.tags:
            tag_conditions = []
            for i, tag in enumerate(search_request.tags):
                tag_conditions.append(f"d.tags::text ILIKE :tag_{i}")
                params[f"tag_{i}"] = f"%{tag}%"
            filters.append(f"({' OR '.join(tag_conditions)})")
        
        # Add WHERE clause
        if filters:
            where_clause = " AND " + " AND ".join(filters)
            base_query = text(str(base_query) + where_clause)
        
        # Add ORDER BY and LIMIT
        order_limit = text("""
            ORDER BY relevance_score DESC, d.created_at DESC
            LIMIT :limit OFFSET :offset
        """)
        
        params["limit"] = search_request.limit
        params["offset"] = search_request.offset
        
        final_query = text(str(base_query) + str(order_limit))
        return final_query, params
    
    def _build_count_query(self, search_request: SearchRequest):
        """Build the count query for total results."""
        base_query = text("""
            SELECT COUNT(DISTINCT d.doc_id)
            FROM documents d
            LEFT JOIN pages p ON d.doc_id = p.doc_id
            LEFT JOIN audio_segments a ON d.doc_id = a.doc_id
            LEFT JOIN video_segments v ON d.doc_id = v.doc_id
            WHERE (
                (p.tsv @@ plainto_tsquery('russian', :query)) OR
                (a.tsv @@ plainto_tsquery('russian', :query)) OR
                (v.tsv @@ plainto_tsquery('russian', :query))
            )
        """)
        
        # Add same filters as search query
        filters = []
        params = {"query": search_request.query}
        
        if search_request.content_type:
            filters.append("d.content_type = :content_type")
            params["content_type"] = search_request.content_type.value
        
        if search_request.author:
            filters.append("d.author ILIKE :author")
            params["author"] = f"%{search_request.author}%"
        
        if search_request.date_from:
            filters.append("d.created_at >= :date_from")
            params["date_from"] = search_request.date_from
        
        if search_request.date_to:
            filters.append("d.created_at <= :date_to")
            params["date_to"] = search_request.date_to
        
        if search_request.tags:
            tag_conditions = []
            for i, tag in enumerate(search_request.tags):
                tag_conditions.append(f"d.tags::text ILIKE :tag_{i}")
                params[f"tag_{i}"] = f"%{tag}%"
            filters.append(f"({' OR '.join(tag_conditions)})")
        
        if filters:
            where_clause = " AND " + " AND ".join(filters)
            base_query = text(str(base_query) + where_clause)
        
        return base_query, params
    
    async def get_suggestions(
        self, 
        db: Session, 
        query: str, 
        limit: int = 10
    ) -> List[str]:
        """Get search suggestions based on query."""
        # Simple implementation - can be enhanced with more sophisticated suggestions
        suggestions = []
        
        # Get suggestions from document titles
        title_suggestions = db.execute(text("""
            SELECT DISTINCT title
            FROM documents
            WHERE title ILIKE :query
            ORDER BY title
            LIMIT :limit
        """), {"query": f"%{query}%", "limit": limit}).fetchall()
        
        suggestions.extend([row.title for row in title_suggestions])
        
        # Get suggestions from authors
        author_suggestions = db.execute(text("""
            SELECT DISTINCT author
            FROM documents
            WHERE author ILIKE :query AND author IS NOT NULL
            ORDER BY author
            LIMIT :limit
        """), {"query": f"%{query}%", "limit": limit}).fetchall()
        
        suggestions.extend([row.author for row in author_suggestions])
        
        return suggestions[:limit]


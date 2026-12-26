import psycopg
from fastapi import APIRouter, HTTPException

from app.schemas.search import SearchRequest, SearchResponse
from app.services.retrieval import retrieve

router = APIRouter(prefix="/api/v1", tags=["search"])


@router.post("/search")
def search(request: SearchRequest) -> SearchResponse:
    try:
        return retrieve(request)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except (psycopg.Error, RuntimeError, OSError) as exc:
        raise HTTPException(503, "Search unavailable. Check database and model setup.") from exc

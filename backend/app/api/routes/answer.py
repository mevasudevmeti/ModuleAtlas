import psycopg
from fastapi import APIRouter, HTTPException

from app.schemas.answer import AnswerRequest, AnswerResponse
from app.services.answering import answer

router = APIRouter(prefix="/api/v1", tags=["answers"])


@router.post("/ask")
async def ask(request: AnswerRequest) -> AnswerResponse:
    try:
        return await answer(request)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except (psycopg.Error, RuntimeError, OSError) as exc:
        raise HTTPException(503, "Check the local database, embedding model and Ollama server.") from exc

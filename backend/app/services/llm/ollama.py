from time import perf_counter

import httpx
from pydantic import BaseModel, Field, ValidationError

from app.core.config import Settings
from app.services.llm.base import LLMResult, LLMService


class Message(BaseModel):
    content: str


class Completion(BaseModel):
    model: str
    message: Message
    done: bool
    done_reason: str | None = None
    prompt_eval_count: int = Field(ge=0)
    eval_count: int = Field(ge=0)


class OllamaService(LLMService):
    def __init__(self, settings: Settings, *, schema: dict | None = None):
        self.settings = settings
        self.schema = schema

    async def generate(self, system_prompt: str, user_prompt: str) -> LLMResult:
        settings = self.settings
        body = {
            "model": settings.ollama_model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
            "options": {
                "temperature": 0,
                "num_ctx": settings.context_tokens,
                "num_predict": settings.answer_tokens,
            },
        }
        if self.schema is not None:
            body["format"] = self.schema
        start = perf_counter()
        try:
            async with httpx.AsyncClient(timeout=settings.ollama_timeout_seconds, trust_env=False) as client:
                response = await client.post(
                    f"http://127.0.0.1:{settings.ollama_port}/api/chat", json=body
                )
                response.raise_for_status()
                result = Completion.model_validate_json(response.content)
        except (httpx.HTTPError, ValidationError) as exc:
            raise RuntimeError("Ollama unavailable or returned an invalid response") from exc
        if not result.done or result.done_reason == "length":
            raise RuntimeError("Ollama did not complete generation")
        return LLMResult(
            text=result.message.content,
            model=result.model,
            input_tokens=result.prompt_eval_count,
            output_tokens=result.eval_count,
            latency_ms=round((perf_counter() - start) * 1000),
        )

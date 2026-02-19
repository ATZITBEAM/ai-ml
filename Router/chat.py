from __future__ import annotations

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from services.chat_service import chat_once

router = APIRouter(prefix="/chat", tags=["Chat"])


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=10_000)
    session_id: str | None = Field(default=None, description="Client-generated UUID recommended")
    user_id: str | None = Field(default=None, description="Optional app user id")
    use_rag: bool = True
    top_k: int = Field(default=4, ge=1, le=12)


class ChatResponse(BaseModel):
    session_id: str
    answer: str
    sources: list[dict] = []


@router.post("", response_model=ChatResponse)
async def chat(request: ChatRequest):
    try:
        result = await chat_once(
            question=request.question,
            session_id=request.session_id,
            user_id=request.user_id,
            use_rag=request.use_rag,
            top_k=request.top_k,
        )
        return ChatResponse(**result)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


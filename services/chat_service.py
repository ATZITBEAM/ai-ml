from __future__ import annotations

import uuid

from services.llm_ollama import OllamaLLM
from services.rag_system import rag
from services.supabase_chat_store import ensure_session, store_message


def _build_prompt(*, question: str, retrieved: list, use_rag: bool) -> tuple[str, list[dict]]:
    sources: list[dict] = []
    context = ""

    if use_rag and retrieved:
        sources = [
            {"source_id": r.source_id, "source_path": r.source_path, "score": r.score}
            for r in retrieved
        ]
        blocks = []
        for i, r in enumerate(retrieved, start=1):
            blocks.append(f"[Source {i}] ({r.source_path})\n{r.text}")
        context = "\n\n".join(blocks)

    prompt = (
        "You are a helpful AI assistant.\n"
        "If you use sources, cite them as [Source 1], [Source 2], etc.\n\n"
    )

    if context:
        prompt += f"Context:\n{context}\n\n"

    prompt += f"User question:\n{question}\n\nAssistant answer:"
    return prompt, sources


async def chat_once(
    *,
    question: str,
    session_id: str | None,
    user_id: str | None,
    use_rag: bool,
    top_k: int,
) -> dict:
    if not question or not question.strip():
        raise ValueError("question is required")

    sid = ensure_session(session_id=session_id, user_id=user_id)
    store_message(session_id=sid, user_id=user_id, role="user", content=question)

    retrieved = rag.retrieve(question, top_k=top_k) if use_rag else []
    prompt, sources = _build_prompt(question=question, retrieved=retrieved, use_rag=use_rag)

    llm = OllamaLLM()
    answer = await llm.generate(prompt=prompt)

    store_message(
        session_id=sid,
        user_id=user_id,
        role="assistant",
        content=answer,
        sources=sources,
    )

    return {"session_id": sid or str(uuid.uuid4()), "answer": answer, "sources": sources}


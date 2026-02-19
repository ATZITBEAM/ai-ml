from __future__ import annotations

import datetime as dt
import uuid
from typing import Any

from config.dbconnection import supabase


def _now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def ensure_session(*, session_id: str | None, user_id: str | None) -> str:
    """
    Creates a session row if missing. Returns session_id.
    Safe to call on every request.
    """
    sid = session_id or str(uuid.uuid4())

    # Try insert; if exists, ignore.
    # NOTE: supabase-py doesn't support "upsert ignore" nicely across all versions,
    # so we do insert and swallow duplicate key errors by catching generic exceptions.
    try:
        supabase.table("chat_sessions").insert(
            {"id": sid, "user_id": user_id, "created_at": _now_iso()}
        ).execute()
    except Exception:
        pass

    return sid


def store_message(
    *,
    session_id: str,
    user_id: str | None,
    role: str,
    content: str,
    sources: list[dict[str, Any]] | None = None,
) -> None:
    payload: dict[str, Any] = {
        "id": str(uuid.uuid4()),
        "session_id": session_id,
        "user_id": user_id,
        "role": role,
        "content": content,
        "sources": sources or [],
        "created_at": _now_iso(),
    }
    supabase.table("chat_messages").insert(payload).execute()


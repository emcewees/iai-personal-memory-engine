"""Project scoping for recall served into a live conversation.

The store is shared by every session of every project. Semantic recall is
blind to that: a turn another session captured minutes ago in a different
project can be the nearest neighbour of this session's cue (most visibly when
the two conversations talk about the same thing, or about each other), and the
agent then adopts a parallel thread as its own.

A record is excluded from a session's recall when ALL of these hold:

- the record's capture ``cwd`` and the asking session's ``cwd`` are both known
  and differ,
- the record belongs to a different session,
- the record is recent (within ``IAI_MCP_RECALL_SCOPE_WINDOW_SEC``, default
  6 h) -- an old record is history, not a parallel thread, so long-term
  cross-project memory is untouched.

Anything unknown fails open: no ``cwd`` on either side, no timestamp, or a
disabled window serves the record exactly as before.
"""
from __future__ import annotations

import logging
import os
from datetime import datetime, timezone
from typing import Any

logger = logging.getLogger(__name__)

SCOPE_WINDOW_ENV = "IAI_MCP_RECALL_SCOPE_WINDOW_SEC"
SCOPE_WINDOW_DEFAULT_SEC = 21600.0


def scope_window_sec() -> float:
    """Seconds a record stays "parallel-thread recent"; <= 0 disables scoping."""
    try:
        value = float(os.environ.get(SCOPE_WINDOW_ENV, SCOPE_WINDOW_DEFAULT_SEC))
    except (TypeError, ValueError):
        return SCOPE_WINDOW_DEFAULT_SEC
    return value if value == value else SCOPE_WINDOW_DEFAULT_SEC


def normalize_cwd(value: Any) -> str:
    return value.strip().rstrip("/") if isinstance(value, str) else ""


def record_cwd(rec: Any) -> str:
    for entry in getattr(rec, "provenance", None) or []:
        if isinstance(entry, dict):
            cwd = normalize_cwd(entry.get("cwd"))
            if cwd:
                return cwd
    return ""


def record_session(rec: Any) -> str:
    for entry in getattr(rec, "provenance", None) or []:
        if isinstance(entry, dict):
            sid = entry.get("session_id")
            if sid and sid != "-":
                return str(sid)
    return "-"


def _age_sec(created_at: Any, now: datetime) -> "float | None":
    if isinstance(created_at, str):
        try:
            created_at = datetime.fromisoformat(created_at)
        except ValueError:
            return None
    if not isinstance(created_at, datetime):
        return None
    if created_at.tzinfo is None:
        created_at = created_at.replace(tzinfo=timezone.utc)
    return (now - created_at).total_seconds()


def is_recent(created_at: Any, now: "datetime | None" = None) -> bool:
    window = scope_window_sec()
    if window <= 0:
        return False
    age = _age_sec(created_at, now or datetime.now(timezone.utc))
    return age is not None and age <= window


def is_parallel_project_record(
    rec: Any,
    *,
    session_id: "str | None",
    cwd: "str | None",
    now: "datetime | None" = None,
) -> bool:
    """True when rec is a recent turn of another session in another project."""
    asking_cwd = normalize_cwd(cwd)
    if not asking_cwd:
        return False
    if not is_recent(getattr(rec, "created_at", None), now):
        return False
    rec_cwd = record_cwd(rec)
    if not rec_cwd or rec_cwd == asking_cwd:
        return False
    return not session_id or record_session(rec) != session_id


def exclude_parallel_project_hits(
    store: Any,
    hits: list,
    *,
    session_id: "str | None",
    cwd: "str | None",
) -> list:
    """Drop recent other-session, other-project hits from a recall response.

    Only hits that are recent and not this session's own are looked up, so a
    recall of old material costs nothing extra. A failed lookup serves the
    hit (fail toward the pre-existing behaviour).
    """
    if not hits or not normalize_cwd(cwd):
        return hits
    now = datetime.now(timezone.utc)
    suspects = [
        h.record_id for h in hits
        if is_recent(getattr(h, "captured_at", None), now)
        and (not session_id or getattr(h, "session_id", None) != session_id)
    ]
    if not suspects:
        return hits
    try:
        records = store.get_batch(suspects, decode="full")
    except Exception as exc:  # noqa: BLE001 -- scoping must never break recall
        logger.debug("recall_scope lookup failed: %s", exc)
        return hits
    excluded = {
        rid for rid in suspects
        if (rec := records.get(rid)) is not None
        and is_parallel_project_record(rec, session_id=session_id, cwd=cwd, now=now)
    }
    if not excluded:
        return hits
    return [h for h in hits if h.record_id not in excluded]

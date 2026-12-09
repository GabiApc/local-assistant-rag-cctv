"""Istoricul conversațiilor: fiecare întrebare + răspuns se salvează în tabelul `messages`.

Folosit pentru depanare și pentru statisticile din dashboard (latență, feedback 👍/👎).
"""
from uuid import UUID

from .db import pool


async def save_message(
    conversation_id: UUID,
    question: str,
    answer: str,
    model: str | None,     # None = răspuns fix, fără LLM
    chunk_ids: list[int],
    latency_ms: int,
) -> int:
    """Salvează o pereche întrebare-răspuns și întoarce id-ul ei (folosit apoi la feedback)."""
    async with pool.connection() as conn:   # la ieșirea din bloc se face commit
        row = await (await conn.execute(
            "INSERT INTO messages (conversation_id, question, answer, model, retrieved_chunk_ids, latency_ms)"
            " VALUES (%s, %s, %s, %s, %s::bigint[], %s) RETURNING id",
            (conversation_id, question, answer, model, chunk_ids, latency_ms),
        )).fetchone()
    return row[0]


async def set_feedback(message_id: int, value: int | None) -> bool:
    """Setează 👍 (1) sau 👎 (-1), ori șterge feedback-ul (None). False dacă mesajul nu există."""
    async with pool.connection() as conn:
        cur = await conn.execute("UPDATE messages SET feedback = %s WHERE id = %s", (value, message_id))
        return cur.rowcount == 1

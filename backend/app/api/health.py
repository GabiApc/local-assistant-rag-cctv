"""GET /api/health: verifică dacă baza de date și Ollama funcționează."""
from fastapi import APIRouter

from .. import llm
from ..config import settings
from ..db import pool

router = APIRouter()


@router.get("/health")
async def health():
    result = {"status": "ok", "database": {}, "ollama": {}}

    # 1. Baza de date: extensia pgvector + câte documente/chunks avem
    try:
        async with pool.connection() as conn:
            row = await (await conn.execute(
                "SELECT (SELECT extversion FROM pg_extension WHERE extname = 'vector'),"
                "       (SELECT count(*) FROM documents),"
                "       (SELECT count(*) FROM chunks)"
            )).fetchone()
        result["database"] = {"ok": True, "pgvector": row[0], "documents": row[1], "chunks": row[2]}
    except Exception as e:
        result["database"] = {"ok": False, "error": str(e)}
        result["status"] = "degraded"

    # 2. Ollama: modelele configurate sunt descărcate?
    try:
        models = await llm.list_models()
        llm_ok = any(m == settings.llm_model or m.startswith(settings.llm_model + ":") for m in models)
        emb_ok = any(m == settings.embed_model or m.startswith(settings.embed_model + ":") for m in models)
        result["ollama"] = {
            "ok": llm_ok and emb_ok,
            "llm_model": {"name": settings.llm_model, "available": llm_ok},
            "embed_model": {"name": settings.embed_model, "available": emb_ok},
        }
        if not (llm_ok and emb_ok):
            result["status"] = "degraded"
    except Exception as e:
        result["ollama"] = {"ok": False, "error": str(e)}
        result["status"] = "degraded"

    return result

"""GET /api/files/{document_id}: servește PDF-ul unui document, ca o citare să-l deschidă.

Browserul deschide PDF-ul în viewer-ul lui; /api/files/7#page=3 sare direct la pagina 3.
Se servesc doar fișierele înregistrate în tabelul documents (nu orice cale de pe disc).
"""
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from ..config import settings
from ..db import pool

router = APIRouter()


@router.get("/files/{document_id}")
async def get_file(document_id: int):
    async with pool.connection() as conn:
        row = await (await conn.execute(
            "SELECT source_type, uri FROM documents WHERE id = %s", (document_id,))).fetchone()
    if not row or row[0] != "pdf":
        raise HTTPException(404, "Documentul nu există sau nu este un PDF")

    raw_dir = (Path(settings.data_dir) / "raw").resolve()
    path = (raw_dir / row[1]).resolve()
    if raw_dir not in path.parents or not path.is_file():   # protecție: doar fișiere din data/raw/
        raise HTTPException(404, "Fișierul nu mai există pe disc")
    return FileResponse(path, media_type="application/pdf", filename=path.name,
                        content_disposition_type="inline")   # inline = se deschide în browser

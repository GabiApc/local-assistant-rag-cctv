"""Documentele din baza de cunoștințe, gestionate din interfață (pagina Date).

    GET    /api/documents              lista documentelor încărcate (+ categoriile existente)
    GET    /api/documents/stats        analiza datelor (EDA), calculată din baza de date (app/eda.py)
    POST   /api/documents/upload       încarcă un PDF de pe calculator (formular multipart)
    POST   /api/documents/url          adaugă un link: PDF de descărcat sau pagină web
    POST   /api/documents/suggest-category   categoria propusă de clasificator, înainte de adăugare
    DELETE /api/documents/{id}         scoate un document (bază de date + manifest + fișierul PDF)

Fac exact ce fac scripturile din linia de comandă (scan / add_url / ingestion): documentul
intră în data/manifest.csv, care rămâne sursa de adevăr, apoi trece prin același pipeline
(extragere -> curățare -> chunks -> embeddings -> PostgreSQL). Dacă ingestia eșuează
(ex: PDF scanat, fără text), totul se anulează: fișierul și rândul din manifest se șterg.
"""
import asyncio
import re
import uuid
from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from pydantic import BaseModel

from .. import classifier, eda
from ..config import settings
from ..db import pool
from ..ingestion import boilerplate
from ..ingestion.add_url import fetch_pdf, fetch_url
from ..ingestion.chunking import make_chunks
from ..ingestion.clean import clean_pages
from ..ingestion.extract import extract_pdf_cached, extract_web
from ..ingestion.manifest import Entry, is_url, read_manifest, write_manifest
from ..ingestion.pipeline import boilerplate_path, ingest_entry

router = APIRouter()

MAX_PDF_BYTES = 100 * 1024 * 1024        # la fel ca client_max_body_size din nginx.conf
FAILED = ("LIPSĂ", "GOL", "EROARE")      # începutul mesajelor de eșec din ingest_entry

# Un singur document procesat odată: manifestul e un fișier comun, iar GPU-ul e oricum unul
_lock = asyncio.Lock()


def _data_dir() -> Path:
    return Path(settings.data_dir)


def _manifest_path() -> Path:
    return _data_dir() / "manifest.csv"


def _clean(value: str | None) -> str | None:
    value = (value or "").strip()
    return value or None


def _category(value: str | None) -> str:
    """Categoria devine nume de folder (data/raw/pdfs/<categorie>/): doar litere mici, cifre, _ și -."""
    cat = re.sub(r"[^a-z0-9_-]+", "_", (value or "").strip().lower()).strip("_")
    if not cat:
        raise HTTPException(422, "Alege o categorie (ex: camere, nvr, general)")
    return cat


async def _ingest_new(entry: Entry, saved_file: Path | None) -> dict:
    """Adaugă intrarea în manifest și o încarcă în bază. La eșec, anulează tot. Se apelează sub _lock."""
    entries = read_manifest(_manifest_path())
    write_manifest(_manifest_path(), entries + [entry])
    try:
        status = await ingest_entry(entry)
    except Exception as e:
        status = f"EROARE: {type(e).__name__}: {e}"
    if status.startswith(FAILED):
        write_manifest(_manifest_path(), entries)          # manifestul revine la forma de dinainte
        if saved_file:
            saved_file.unlink(missing_ok=True)
        raise HTTPException(422, f"Documentul nu a putut fi încărcat. {status}")

    async with pool.connection() as conn:
        row = await (await conn.execute(
            "SELECT id, title, (SELECT count(*) FROM chunks WHERE document_id = d.id) "
            "FROM documents d WHERE uri = %s", (entry.uri,))).fetchone()
    return {"id": row[0], "title": row[1], "chunks": row[2], "status": status}


@router.get("/documents")
async def list_documents():
    async with pool.connection() as conn:
        rows = await (await conn.execute(
            """SELECT d.id, d.source_type, d.uri, d.source_url, d.title, d.vendor, d.category,
                      d.doc_type, d.language, d.n_pages, d.ingested_at, count(c.id) AS n_chunks,
                      coalesce(sum(c.n_words), 0) AS n_words, d.metadata->'quality' AS quality
               FROM documents d LEFT JOIN chunks c ON c.document_id = d.id
               GROUP BY d.id ORDER BY d.ingested_at DESC""")).fetchall()
    cols = ["id", "source_type", "uri", "source_url", "title", "vendor", "category", "doc_type",
            "language", "n_pages", "ingested_at", "n_chunks", "n_words", "quality"]
    docs = [dict(zip(cols, r)) for r in rows]
    return {
        "documents": docs,
        "categories": sorted({d["category"] for d in docs if d["category"]}),
        "doc_types": sorted({d["doc_type"] for d in docs if d["doc_type"]}),
    }


@router.get("/documents/stats")
async def document_stats():
    """Analiza datelor pentru pagina Date: categorii, missing values, lungimi, etichete, cuvinte, harta PCA."""
    return await eda.stats()


@router.post("/documents/upload")
async def upload_document(
    file: UploadFile = File(...),
    category: str = Form(""),
    title: str | None = Form(None),
    vendor: str | None = Form(None),
    doc_type: str | None = Form(None),
    language: str | None = Form(None),
    source_url: str | None = Form(None),
):
    cat = _category(category)
    data = await file.read(MAX_PDF_BYTES + 1)
    if len(data) > MAX_PDF_BYTES:
        raise HTTPException(413, "Fișierul depășește 100 MB")
    if not data.startswith(b"%PDF"):
        raise HTTPException(415, "Fișierul nu este un PDF valid")
    source_url = _clean(source_url)
    if source_url and not is_url(source_url):
        raise HTTPException(422, "Linkul sursei trebuie să înceapă cu http:// sau https://")

    name = re.sub(r"[^\w.\- ]+", "_", Path(file.filename or "document").name).strip() or "document"
    if not name.lower().endswith(".pdf"):
        name += ".pdf"
    folder = _data_dir() / "raw" / "pdfs" / cat
    path = folder / name
    uri = path.relative_to(_data_dir() / "raw").as_posix()

    async with _lock:
        if path.exists() or any(e.uri == uri for e in read_manifest(_manifest_path())):
            raise HTTPException(409, f"Există deja un document cu numele {name} în categoria {cat}")
        folder.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        entry = Entry("pdf", uri, source_url=source_url, title=_clean(title), vendor=_clean(vendor),
                      category=cat, doc_type=_clean(doc_type), language=_clean(language))
        return await _ingest_new(entry, path)


class UrlRequest(BaseModel):
    url: str
    category: str
    vendor: str | None = None
    doc_type: str | None = None
    language: str | None = None


@router.post("/documents/url")
async def add_document_url(req: UrlRequest):
    url = req.url.strip()
    if not is_url(url):
        raise HTTPException(422, "Linkul trebuie să înceapă cu http:// sau https://")
    cat = _category(req.category)

    async with _lock:
        entries = read_manifest(_manifest_path())
        if any(url in (e.uri, e.source_url) for e in entries):
            raise HTTPException(409, "Acest link este deja în baza de cunoștințe")
        try:
            # descărcarea / citirea paginii e sincronă (httpx): o rulăm într-un fir separat
            entry, warning = await asyncio.to_thread(
                fetch_url, url, cat, _data_dir(), {e.uri for e in entries},
                _clean(req.vendor), _clean(req.doc_type), _clean(req.language))
        except Exception as e:
            raise HTTPException(422, f"Nu am putut folosi linkul: {e}")
        saved = _data_dir() / "raw" / entry.uri if entry.source_type == "pdf" else None
        result = await _ingest_new(entry, saved)
    return result | {"warning": warning}


def _pages_for_suggestion(data: bytes | None, url: str | None) -> list:
    """Paginile curățate ale unui document care NU e încă în bază: PDF trimis sau link (PDF ori pagină web).
    Aceeași extragere și curățare ca la ingestie; PDF-ul ajunge în cache, deci „Adaugă” nu-l mai extrage o dată."""
    if url:
        got = fetch_pdf(url)
        if got is None:
            return clean_pages(extract_web(url).pages)
        data = got[0]
    tmp = _data_dir() / "cache" / "sugestii" / f"{uuid.uuid4().hex}.pdf"
    tmp.parent.mkdir(parents=True, exist_ok=True)
    try:
        tmp.write_bytes(data)
        return clean_pages(extract_pdf_cached(tmp, _data_dir(), settings.pdf_engine).pages)
    finally:
        tmp.unlink(missing_ok=True)


@router.post("/documents/suggest-category")
async def suggest_category(file: UploadFile | None = File(None), url: str | None = Form(None)):
    """Categoria propusă de clasificator pentru un document nou, înainte de încărcare (nu scrie nimic în bază).

    Documentul trece prin extragere, curățare și împărțire în chunks, ca la ingestie; fiecare chunk primește o
    categorie (bge-m3 + Logistic Regression, notebook-ul 05), iar propunerea e votul majoritar. known = False:
    documentul nu seamănă cu fișele de training (notebook-ul 05, secțiunea 6.1), deci propunerea nu e de încredere."""
    url = _clean(url)
    data = None
    if file is not None:
        data = await file.read(MAX_PDF_BYTES + 1)
        if len(data) > MAX_PDF_BYTES:
            raise HTTPException(413, "Fișierul depășește 100 MB")
        if not data.startswith(b"%PDF"):
            raise HTTPException(415, "Fișierul nu este un PDF valid")
    elif not url or not is_url(url):
        raise HTTPException(422, "Trimite un PDF sau un link care începe cu http:// sau https://")
    try:
        pages = await asyncio.to_thread(_pages_for_suggestion, data, None if data else url)
    except Exception as e:
        raise HTTPException(422, f"Nu am putut citi documentul: {e}")
    # paragrafele repetate (text legal, descrieri de tehnologii), ca la ingestie
    pages, _ = boilerplate.strip(pages, "", boilerplate.load(boilerplate_path()))
    texts = [c.text for c in make_chunks(pages)]
    if not texts:
        raise HTTPException(422, "Nu am extras text din document (PDF scanat?)")
    try:
        return await classifier.suggest(texts)
    except RuntimeError as e:
        raise HTTPException(503, f"Clasificatorul nu e disponibil: {e}")


@router.delete("/documents/{document_id}")
async def delete_document(document_id: int):
    async with _lock:
        async with pool.connection() as conn:
            row = await (await conn.execute(
                "DELETE FROM documents WHERE id = %s RETURNING source_type, uri", (document_id,))).fetchone()
        if not row:
            raise HTTPException(404, "Documentul nu există")
        source_type, uri = row

        entries = read_manifest(_manifest_path())
        write_manifest(_manifest_path(), [e for e in entries if e.uri != uri])

        # PDF-ul se șterge și de pe disc (altfel scan l-ar adăuga din nou), dar doar din data/raw/pdfs/
        if source_type == "pdf":
            pdfs_dir = (_data_dir() / "raw" / "pdfs").resolve()
            path = (_data_dir() / "raw" / uri).resolve()
            if pdfs_dir in path.parents:
                path.unlink(missing_ok=True)
    return {"deleted": document_id, "uri": uri}

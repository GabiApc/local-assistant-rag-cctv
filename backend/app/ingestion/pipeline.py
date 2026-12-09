"""Pipeline-ul de ingestie: manifest -> extragere -> curățare -> chunks -> embeddings -> PostgreSQL.

Este incremental: un document deja încărcat, cu același conținut (hash), este sărit.
Dacă un document s-a schimbat, chunk-urile lui vechi sunt șterse și înlocuite.
"""
import asyncio
import hashlib
import json
from pathlib import Path

import numpy as np

from .. import llm
from ..config import settings
from ..db import pool
from .chunking import CHUNKING_VERSION, make_chunks, make_context
from . import boilerplate
from .clean import clean_pages
from .extract import extract_cached
from .manifest import Entry, default_title
from .quality import detect_language

EMBED_BATCH = 16


def boilerplate_path() -> Path:
    return Path(settings.data_dir) / "boilerplate.json"


async def rebuild_boilerplate(entries: list[Entry]) -> dict:
    """Recalculează lista paragrafelor repetate pe toate documentele (în ordinea din manifest)
    și o salvează în data/boilerplate.json. Extragerile rămân în cache pentru ingestia care urmează."""
    docs = []
    for e in entries:
        try:
            ex = await asyncio.to_thread(extract_cached, e.source_type, e.uri, Path(settings.data_dir),
                                         settings.pdf_engine)
        except Exception:
            continue                          # documentul cu probleme e raportat la ingestie
        docs.append((e.uri, clean_pages(ex.pages)))
    table = boilerplate.build(docs)
    boilerplate.save(table, boilerplate_path())
    return table


async def ingest_entry(entry: Entry, max_words: int = 250, overlap_words: int = 50,
                       force: bool = False, boiler: dict | None = None) -> str:
    """boiler = lista paragrafelor repetate (vezi boilerplate.py); implicit, cea din data/boilerplate.json."""
    # 1. extragere (într-un fir separat: e lentă și ar bloca serverul, inclusiv chat-ul, cât durează)
    try:
        ex = await asyncio.to_thread(extract_cached, entry.source_type, entry.uri, Path(settings.data_dir),
                                     settings.pdf_engine)
    except FileNotFoundError as e:
        return f"LIPSĂ: {e}"

    # 2. curățare + hash (pe textul curățat: detectăm doar schimbări reale de conținut)
    pages = clean_pages(ex.pages)
    # textul legal și descrierile de tehnologii repetate în multe fișe (păstrate într-una singură)
    pages, removed = boilerplate.strip(pages, entry.uri, boiler if boiler is not None
                                       else boilerplate.load(boilerplate_path()))
    title = entry.title or ex.title or default_title(entry.uri)
    # limba din manifest are prioritate; dacă lipsește, o detectăm din text
    detected = detect_language("\n".join(t for _, t in pages))
    language = entry.language or detected
    meta = {"quality": ex.quality, "language_detected": detected, "boilerplate": removed}
    source_url = entry.source_url or (entry.uri if entry.source_type == "web" else None)
    # în hash intră și setările de împărțire, titlul și producătorul (fac parte din contextul
    # fiecărui chunk, deci și din embeddings): dacă le schimbi, documentul se reîncarcă
    settings_key = (f"chunking=v{CHUNKING_VERSION}|max={max_words}|overlap={overlap_words}"
                    f"|title={title}|vendor={entry.vendor or ''}")
    content_hash = hashlib.sha256(("\n".join(t for _, t in pages) + settings_key).encode()).hexdigest()

    async with pool.connection() as conn:
        row = await (await conn.execute(
            "SELECT id, content_hash FROM documents WHERE uri = %s", (entry.uri,))).fetchone()
        if row and row[1] == content_hash and not force:
            # textul e același, dar metadatele din manifest (categorie, producător...) se pot
            # schimba: le actualizăm direct, fără să recalculăm chunk-urile și embeddings
            cur = await conn.execute(
                """UPDATE documents SET source_url = %s, vendor = %s, category = %s, doc_type = %s, language = %s
                   WHERE id = %s AND (source_url, vendor, category, doc_type, language)
                         IS DISTINCT FROM (%s, %s, %s, %s, %s)""",
                (source_url, entry.vendor, entry.category, entry.doc_type, language, row[0],
                 source_url, entry.vendor, entry.category, entry.doc_type, language))
            # scorul de calitate se recalculează mereu (nu schimbă chunk-urile)
            await conn.execute("UPDATE documents SET metadata = metadata || %s::jsonb WHERE id = %s",
                               (json.dumps(meta), row[0]))
            return "neschimbat, metadate actualizate" if cur.rowcount else "neschimbat, sărit"

        # 3. chunks
        chunks = make_chunks(pages, max_words=max_words, overlap_words=overlap_words)
        if not chunks:
            return "GOL: nu am extras text (PDF scanat? ar avea nevoie de OCR)"

        contexts = [make_context(title, c.section, entry.vendor) for c in chunks]

        # 4. embeddings: pe context + text, ca vectorul să "știe" din ce document e chunk-ul
        vectors = []
        inputs = [f"{ctx}\n{c.text}" for ctx, c in zip(contexts, chunks)]
        for i in range(0, len(inputs), EMBED_BATCH):
            vectors += await llm.embed(inputs[i:i + EMBED_BATCH])

        # 5. salvare într-o singură tranzacție (totul sau nimic)
        async with conn.transaction():
            if row:
                await conn.execute("DELETE FROM documents WHERE id = %s", (row[0],))   # cascade -> chunks
            doc_id = (await (await conn.execute(
                """INSERT INTO documents (source_type, uri, source_url, title, vendor, category,
                                          doc_type, language, n_pages, content_hash, metadata)
                   VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s) RETURNING id""",
                (entry.source_type, entry.uri, source_url,
                 title, entry.vendor, entry.category, entry.doc_type, language, ex.n_pages,
                 content_hash, json.dumps({"max_words": max_words, "overlap_words": overlap_words, **meta})),
            )).fetchone())[0]
            async with conn.cursor() as cur:
                await cur.executemany(
                    """INSERT INTO chunks (document_id, chunk_index, section, context, page_start,
                                           page_end, text, n_words, embedding)
                       VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)""",
                    [(doc_id, i, c.section, ctx, c.page_start, c.page_end, c.text, c.n_words,
                      np.asarray(v, dtype=np.float32))
                     for i, (c, ctx, v) in enumerate(zip(chunks, contexts, vectors))],
                )
    return f"OK: {len(chunks)} bucăți" + (" (actualizat)" if row else "")

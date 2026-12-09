"""Căutarea chunk-urilor relevante pentru o întrebare (partea "R" din RAG).

Patru strategii, comparate în evaluare:
  - dense:  după sens. Întrebarea devine vector (bge-m3), căutăm vectorii cei mai apropiați
            în PostgreSQL (pgvector, distanța cosinus). Bună la reformulări și între limbi
            (întrebare în română, fișă tehnică în engleză).
  - bm25:   după cuvinte cheie, algoritmul BM25 (rank_bm25). Bun la coduri de model
            (DH-IPC-HFW5859T1), termeni exacți (WDR, PoE), cifre. Ține cont de cât de rar e un
            cuvânt (IDF): "WDR" contează mai mult decât "camera". Parametrii k1 = 0,5 și b = 0,3
            (config.py): codul repetat și chunk-urile scurte nu mai câștigă din oficiu.
  - fts:    după cuvinte cheie, cu full-text search din PostgreSQL (coloana tsv). Clasamentul
            ts_rank nu are IDF; o păstrăm ca termen de comparație pentru BM25.
  - hybrid: combină dense + bm25 prin Reciprocal Rank Fusion (RRF): un chunk aflat sus în
            ambele liste câștigă. Lista BM25 are greutatea rag_bm25_weight = 0,25: întrebările sunt
            în română, fișele în engleză, deci BM25 potrivește aproape doar codul modelului; cu vot
            egal, împingea în jos chunk-ul bun găsit de dense. Opțional (rag_max_per_doc > 0), din
            același document intră cel mult atâtea chunks; pe fișele tehnice limita strica rezultatele
            (o întrebare cere o singură fișă), deci e oprită. Măsurătorile: notebooks/03_evaluare_cautare.ipynb.
            Apoi reranking (reranker.py): primii rerank_candidates = 20 candidați RRF sunt citiți împreună cu
            întrebarea de un cross-encoder (bge-reranker-v2-m3) și puși în ordinea scorului lui; din ei intră
            în prompt primii k. Măsurat în scripts/evaluare_reranker.py (MRR 0,68 -> 0,79 pe întrebările în
            română). Dacă serviciul nu răspunde, rămâne ordinea RRF.
Toate acceptă un filtru opțional pe categorie (metadate), folosit de clasificator.
"""
import logging
import re
import time
import unicodedata
from dataclasses import asdict, dataclass

import httpx
import numpy as np
from rank_bm25 import BM25Okapi

from . import llm, reranker
from .config import settings
from .db import pool

log = logging.getLogger(__name__)

STRATEGIES = ("dense", "bm25", "fts", "hybrid")
RRF_K = 60   # constanta din formula RRF: scor = sum(1 / (RRF_K + loc))

# Cuvinte foarte frecvente care nu ajută la căutarea după cuvinte cheie (fără diacritice, ca în tokenize)
STOPWORDS = set("""
a ai al ale am ar are as au ca cat cate cati ce cel cea cei cele ceva cine cu cum da daca de
despre din dintre e este eu fi fie fost in intr intre isi la le li lor lui ma mai mi mult ne nici
nu o ori pe pentru prin sa sau se si sunt tu un una unde unei unui va vor
an and are as at be by can do does for from has have how i if in is it its of on or that the
their this to was what when where which who why will with you your
""".split())


@dataclass
class Hit:
    """Un chunk găsit, cu tot ce trebuie pentru prompt și pentru citare."""
    chunk_id: int
    document_id: int
    title: str
    context: str
    section: str | None
    text: str
    page_start: int | None
    page_end: int | None
    source_type: str
    uri: str
    source_url: str | None
    category: str | None
    score: float

    def to_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------- tokenization (BM25)

def _strip_diacritics(s: str) -> str:
    return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()


def tokenize(text: str) -> list[str]:
    """Cuvinte pentru BM25: litere mici, fără diacritice, fără cuvinte de legătură.

    Codurile de model rămân întregi ȘI se adaugă și părțile lor:
    "DH-IPC-HFW5859T1" -> ["dh-ipc-hfw5859t1", "dh", "ipc", "hfw5859t1"],
    ca să fie găsite și după codul complet, și după o parte din el.
    """
    tokens = []
    for tok in re.findall(r"\w+(?:[-./]\w+)*", _strip_diacritics(text.lower())):
        tokens.append(tok)
        if re.search(r"[-./]", tok):
            tokens += [p for p in re.split(r"[-./]", tok) if p]
    return [t for t in tokens if t not in STOPWORDS]


class _BM25Cache:
    """Indexul BM25 stă în memorie; se reconstruiește automat când chunk-urile din bază se schimbă."""
    signature: tuple | None = None
    ids: list[int] = []
    doc_ids: np.ndarray = np.array([])
    bm25: BM25Okapi | None = None


_bm25 = _BM25Cache()


async def _bm25_index(conn) -> _BM25Cache:
    sig = await (await conn.execute("SELECT count(*), coalesce(max(id), 0), coalesce(sum(id), 0) FROM chunks")).fetchone()
    if sig != _bm25.signature:
        rows = await (await conn.execute(
            "SELECT id, document_id, coalesce(context, '') || ' ' || text FROM chunks ORDER BY id")).fetchall()
        _bm25.ids = [r[0] for r in rows]
        _bm25.doc_ids = np.array([r[1] for r in rows])
        _bm25.bm25 = BM25Okapi([tokenize(r[2]) for r in rows], k1=settings.bm25_k1,
                               b=settings.bm25_b) if rows else None
        _bm25.signature = sig
    return _bm25


# ---------------------------------------------------------------- strategiile

async def _dense(conn, question: str, k: int, category: str | None) -> list[tuple[int, float]]:
    qvec = np.asarray((await llm.embed([question]))[0], dtype=np.float32)
    async with conn.transaction():
        # cu filtru pe categorie, indexul HNSW continuă căutarea până găsește k rezultate
        await conn.execute("SET LOCAL hnsw.iterative_scan = relaxed_order")
        rows = await (await conn.execute(
            """SELECT c.id, 1 - (c.embedding <=> %(q)s) AS score
               FROM chunks c JOIN documents d ON d.id = c.document_id
               WHERE %(cat)s::text IS NULL OR d.category = %(cat)s
               ORDER BY c.embedding <=> %(q)s LIMIT %(k)s""",
            {"q": qvec, "cat": category, "k": k})).fetchall()
    return sorted(((r[0], float(r[1])) for r in rows), key=lambda x: -x[1])


async def _bm25_search(conn, question: str, k: int, category: str | None) -> list[tuple[int, float]]:
    idx = await _bm25_index(conn)
    tokens = tokenize(question)
    if idx.bm25 is None or not tokens:
        return []
    scores = idx.bm25.get_scores(tokens)
    if category:
        allowed = {r[0] for r in await (await conn.execute(
            "SELECT id FROM documents WHERE category = %s", (category,))).fetchall()}
        scores = np.where(np.isin(idx.doc_ids, list(allowed)), scores, 0.0)
    top = np.argsort(-scores)[:k]
    return [(idx.ids[i], float(scores[i])) for i in top if scores[i] > 0]


async def _fts(conn, question: str, k: int, category: str | None) -> list[tuple[int, float]]:
    # cuvintele întrebării, așa cum le împarte Postgres, legate cu SAU (|)
    lexemes = await (await conn.execute(
        "SELECT lexeme FROM unnest(to_tsvector('simple', %s))", (question,))).fetchall()
    terms = [l[0] for l in lexemes if _strip_diacritics(l[0]) not in STOPWORDS]
    if not terms:
        return []
    query = " | ".join("'" + t.replace("'", "''") + "'" for t in terms)
    rows = await (await conn.execute(
        """SELECT c.id, ts_rank_cd(c.tsv, to_tsquery('simple', %(q)s)) AS score
           FROM chunks c JOIN documents d ON d.id = c.document_id
           WHERE c.tsv @@ to_tsquery('simple', %(q)s)
             AND (%(cat)s::text IS NULL OR d.category = %(cat)s)
           ORDER BY score DESC LIMIT %(k)s""",
        {"q": query, "cat": category, "k": k})).fetchall()
    return [(r[0], float(r[1])) for r in rows]


def rrf(*rankings: list[tuple[int, float]], weights: tuple[float, ...] | None = None) -> list[tuple[int, float]]:
    """Reciprocal Rank Fusion: fiecare listă dă greutate/(RRF_K + loc); punctele se adună.
    Fără weights, toate listele au greutatea 1."""
    points: dict[int, float] = {}
    for ranking, weight in zip(rankings, weights or [1.0] * len(rankings)):
        for place, (chunk_id, _) in enumerate(ranking):
            points[chunk_id] = points.get(chunk_id, 0.0) + weight / (RRF_K + place)
    return sorted(points.items(), key=lambda x: -x[1])


async def _cap_per_document(conn, ranked: list[tuple[int, float]], k: int,
                            max_per_doc: int) -> list[tuple[int, float]]:
    """Primele k chunks din clasament, cu cel mult max_per_doc din același document (0 = fără limită)."""
    if max_per_doc <= 0:
        return ranked[:k]
    rows = await (await conn.execute(
        "SELECT id, document_id FROM chunks WHERE id = ANY(%s)", ([cid for cid, _ in ranked],))).fetchall()
    doc_of = dict(rows)
    taken: dict[int, int] = {}
    out = []
    for cid, score in ranked:
        doc = doc_of.get(cid)
        if taken.get(doc, 0) < max_per_doc:
            taken[doc] = taken.get(doc, 0) + 1
            out.append((cid, score))
            if len(out) == k:
                break
    return out


async def _hydrate(conn, ranked: list[tuple[int, float]]) -> list[Hit]:
    """Din (id, scor) -> obiecte Hit complete, în aceeași ordine."""
    if not ranked:
        return []
    rows = await (await conn.execute(
        """SELECT c.id, c.document_id, d.title, c.context, c.section, c.text, c.page_start, c.page_end,
                  d.source_type, d.uri, d.source_url, d.category
           FROM chunks c JOIN documents d ON d.id = c.document_id WHERE c.id = ANY(%s)""",
        ([cid for cid, _ in ranked],))).fetchall()
    by_id = {r[0]: r for r in rows}
    return [Hit(*by_id[cid], score=round(score, 4)) for cid, score in ranked if cid in by_id]


async def _rerank(conn, question: str, fused: list[tuple[int, float]],
                  trace: dict | None) -> list[tuple[int, float]]:
    """Primii rerank_candidates candidați din RRF, în ordinea dată de reranker (scorul lui devine scorul chunk-ului);
    restul listei rămâne după ei, cu scorul RRF. Dacă serviciul nu răspunde, lista rămâne neschimbată."""
    cand = await _hydrate(conn, fused[:settings.rerank_candidates])
    if not cand:
        return fused
    t0 = time.perf_counter()
    try:
        scores = await reranker.scores(question, [reranker.document(h.context, h.text) for h in cand])
    except (httpx.HTTPError, KeyError, ValueError) as e:
        log.warning("reranker indisponibil (%r): rămâne ordinea RRF", e)
        if trace is not None:
            trace.update(rerank_error=type(e).__name__)
        return fused
    order = np.argsort(-np.asarray(scores), kind="stable")
    if trace is not None:
        trace.update(rerank_candidates=len(cand), rerank_model=settings.rerank_model,
                     rerank_ms=round((time.perf_counter() - t0) * 1000))
    return [(cand[j].chunk_id, scores[j]) for j in order] + fused[len(cand):]


async def unknown_codes(codes: list[str]) -> list[str]:
    """Codurile de model care nu apar în niciun chunk (text sau context, care conține titlul fișei).
    Prefixul DH-/DHI- nu contează: fișele scriu de multe ori codul fără el."""
    missing = []
    async with pool.connection() as conn:
        for code in codes:
            bare = re.sub(r"^DHI?-", "", code, flags=re.IGNORECASE)
            row = await (await conn.execute(
                "SELECT EXISTS (SELECT 1 FROM chunks WHERE context ILIKE %(p)s OR text ILIKE %(p)s)",
                {"p": f"%{bare}%"})).fetchone()
            if not row[0]:
                missing.append(code)
    return missing


async def vendors() -> list[str]:
    """Mărcile (producătorii) din documente, de ex. ["Dahua"]."""
    async with pool.connection() as conn:
        rows = await (await conn.execute(
            "SELECT DISTINCT vendor FROM documents WHERE vendor IS NOT NULL AND vendor <> ''")).fetchall()
    return [r[0] for r in rows]


async def has_glossary() -> bool:
    """Există un dicționar de termeni în documente (doc_type = 'dictionar')? Refuzul spune atunci
    „Am doar fișe tehnice Dahua și un dicționar de termeni tehnici”, nu doar „fișe tehnice”."""
    async with pool.connection() as conn:
        row = await (await conn.execute(
            "SELECT EXISTS (SELECT 1 FROM documents WHERE doc_type = 'dictionar')")).fetchone()
    return bool(row[0])


async def search(question: str, k: int | None = None, strategy: str | None = None,
                 category: str | None = None, trace: dict | None = None, rerank: bool | None = None) -> list[Hit]:
    """Cele mai relevante k chunks pentru întrebare.
    rerank: la hybrid, reranking-ul cu rerankerul (implicit da, dacă e configurat; vezi reranker.enabled).
    trace (opțional): dicționar completat cu pașii intermediari (strategia, la hybrid listele dense, BM25 și RRF
    cu scorurile și timpii lor, reranking-ul), afișați în chat la „Pașii”."""
    k = k or settings.rag_k
    strategy = strategy or settings.rag_strategy
    if strategy not in STRATEGIES:
        raise ValueError(f"strategie necunoscută: {strategy} (alege din {STRATEGIES})")
    async with pool.connection() as conn:
        if strategy == "dense":
            ranked = await _dense(conn, question, k, category)
        elif strategy == "bm25":
            ranked = await _bm25_search(conn, question, k, category)
        elif strategy == "fts":
            ranked = await _fts(conn, question, k, category)
        else:
            n = settings.rag_candidates
            t0 = time.perf_counter()
            dense = await _dense(conn, question, n, category)
            t1 = time.perf_counter()
            bm25 = await _bm25_search(conn, question, n, category)
            t2 = time.perf_counter()
            fused = rrf(dense, bm25, weights=(1.0, settings.rag_bm25_weight))
            if trace is not None:
                trace.update(candidates=n, bm25_weight=settings.rag_bm25_weight, dense=dense, bm25=bm25, fused=fused,
                             dense_ms=round((t1 - t0) * 1000), bm25_ms=round((t2 - t1) * 1000))
            if reranker.enabled() if rerank is None else rerank:
                fused = await _rerank(conn, question, fused, trace)
            ranked = await _cap_per_document(conn, fused, k, settings.rag_max_per_doc)
        if trace is not None:
            trace.update(strategy=strategy, k=k)
        return await _hydrate(conn, ranked)

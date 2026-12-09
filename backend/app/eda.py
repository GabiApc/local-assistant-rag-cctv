"""Analiza datelor (EDA) pentru pagina Date: GET /api/documents/stats.

Aceleași analize ca în notebooks/05_clasificator.ipynb (secțiunea 2), dar calculate din baza de date, la cerere:
pagina arată mereu corpusul de acum, inclusiv documentele adăugate sau șterse din interfață. Rezultatul se
păstrează în memorie până se schimbă documentele sau chunk-urile (cheia: numărul lor și ultimul id / ultima ingestie).

Diferențe față de notebook:
- cuvintele specifice: TF-IDF + chi² refăcute în numpy (backend-ul nu are scikit-learn), cu aceiași parametri ca
  TfidfVectorizer(strip_accents="unicode", min_df=5, token_pattern=litere, stop_words="english") și chi2;
- harta PCA folosește vectorii din baza de date, adică cei cu care caută aplicația. Ei sunt calculați pe
  „Titlu · Secțiune” + text (notebook-ul: doar textul), deci chunk-urile aceleiași fișe stau mai aproape.
"""
import asyncio
import inspect
import re
import unicodedata
from collections import Counter, defaultdict

import numpy as np

from .db import pool
from .ingestion.pipeline import ingest_entry

# limita de cuvinte a unui chunk, aceeași ca la ingestie
MAX_WORDS = inspect.signature(ingest_entry).parameters["max_words"].default
NO_CATEGORY = "fără categorie"
MIN_DOCS = 5                   # sub atâtea documente, o categorie nu intră în etichete și cuvinte specifice
LABELS_PER_CATEGORY = 6        # etichetele cele mai frecvente din fiecare categorie, pentru harta „valorilor lipsă”
WORDS_PER_CATEGORY = 8
QUALITY_OK = 0.97              # sub acest scor de extragere, pagina Date cere verificarea documentului

# sklearn.feature_extraction.text.ENGLISH_STOP_WORDS (318 cuvinte), ca rezultatele să fie ca în notebook
ENGLISH_STOP_WORDS = frozenset("""
a about above across after afterwards again against all almost alone along already also although always am among
amongst amoungst amount an and another any anyhow anyone anything anyway anywhere are around as at back be became
because become becomes becoming been before beforehand behind being below beside besides between beyond bill both
bottom but by call can cannot cant co con could couldnt cry de describe detail do done down due during each eg eight
either eleven else elsewhere empty enough etc even ever every everyone everything everywhere except few fifteen fifty
fill find fire first five for former formerly forty found four from front full further get give go had has hasnt have
he hence her here hereafter hereby herein hereupon hers herself him himself his how however hundred i ie if in inc
indeed interest into is it its itself keep last latter latterly least less ltd made many may me meanwhile might mill
mine more moreover most mostly move much must my myself name namely neither never nevertheless next nine no nobody
none noone nor not nothing now nowhere of off often on once one only onto or other others otherwise our ours ourselves
out over own part per perhaps please put rather re same see seem seemed seeming seems serious several she should show
side since sincere six sixty so some somehow someone something sometime sometimes somewhere still such system take ten
than that the their them themselves then thence there thereafter thereby therefore therein thereupon these they thick
thin third this those though three through throughout thru thus to together too top toward towards twelve twenty two
un under until up upon us very via was we well were what whatever when whence whenever where whereafter whereas
whereby wherein whereupon wherever whether which while whither who whoever whole whom whose why will with within
without would yet you your yours yourself yourselves
""".split())
TOKEN = re.compile(r"(?u)\b[a-zA-Z][a-zA-Z]+\b")
TABLE_LINE = re.compile(r"(?m)^\|")
TEXT_LINE = re.compile(r"(?m)^\S")

_cache: tuple[tuple, dict] | None = None


async def stats() -> dict:
    global _cache
    async with pool.connection() as conn:
        key = tuple(await (await conn.execute(
            """SELECT (SELECT count(*) FROM documents), (SELECT max(ingested_at) FROM documents),
                      (SELECT count(*) FROM chunks), (SELECT max(id) FROM chunks)""")).fetchone())
        if _cache and _cache[0] == key:
            return _cache[1]
        docs = await (await conn.execute(
            """SELECT id, source_type, title, source_url, vendor, category, doc_type, language, n_pages,
                      metadata->'quality' FROM documents ORDER BY id""")).fetchall()
        chunks = await (await conn.execute(
            "SELECT document_id, section, text, n_words, embedding FROM chunks ORDER BY document_id, chunk_index"
        )).fetchall()
    result = await asyncio.to_thread(compute, docs, chunks)
    _cache = (key, result)
    return result


# ---------------------------------------------------------------- calculul

def compute(doc_rows: list, chunk_rows: list) -> dict:
    cols = ["id", "source_type", "title", "source_url", "vendor", "category", "doc_type", "language", "n_pages", "quality"]
    docs = {r[0]: dict(zip(cols, r)) for r in doc_rows}
    for d in docs.values():
        d["cat"] = d["category"] or NO_CATEGORY
    chunks = [{"doc": r[0], "section": r[1] or "", "text": r[2], "words": r[3] or 0, "embedding": r[4],
               "cat": docs[r[0]]["cat"], "kind": chunk_kind(r[2])} for r in chunk_rows if r[0] in docs]
    cats = sorted({d["cat"] for d in docs.values()})
    n_docs = Counter(d["cat"] for d in docs.values())
    # procentele de fișe și cuvintele specifice cer câteva documente: o categorie cu o singură fișă ar avea
    # toate etichetele ei „în 100% din fișe”, iar cuvintele ei ar fi doar cuvintele acelui document
    big = [c for c in cats if n_docs[c] >= MIN_DOCS]
    words = np.array([c["words"] for c in chunks])
    return {
        "documente": len(docs),
        "bucati": len(chunks),
        "cuvinte": int(words.sum()),
        "cuvinte_mediana": float(np.median(words)) if len(words) else 0,
        "max_cuvinte": MAX_WORDS,
        "categorii": cats,
        "pe_categorie": per_category(docs, chunks, cats),
        "limbi": dict(Counter(d["language"] or "necunoscută" for d in docs.values()).most_common()),
        "tipuri": dict(Counter(d["doc_type"] or "nespecificat" for d in docs.values()).most_common()),
        "producatori": dict(Counter(d["vendor"] or "nespecificat" for d in docs.values()).most_common()),
        "lipsa": missing(docs, chunks),
        "calitate": quality(docs),
        "lungimi": lengths(chunks, cats),
        "compozitie": [{"categorie": c, **{k: sum(1 for x in chunks if x["cat"] == c and x["kind"] == k)
                                            for k in ("tabel", "mixt", "text")}} for c in cats],
        "min_documente": MIN_DOCS,
        "categorii_statistici": big,
        "etichete": labels(docs, chunks, big),
        "cuvinte_specifice": distinctive_words(chunks, big),
        "pca": pca(docs, chunks, cats),
    }


def chunk_kind(text: str) -> str:
    """Tabel (≥ 80% din rânduri sunt rânduri de tabel Markdown), mixt (are și tabel, și text) sau text."""
    rows = len(TABLE_LINE.findall(text))
    if rows and rows >= 0.8 * len(TEXT_LINE.findall(text)):
        return "tabel"
    return "mixt" if rows else "text"


def family(title: str | None) -> str:
    """Familia de produs din codul de model, ca în scripts/clasificator.py:
    'DH-IPC-HDBW2449E-S-IL' -> 'IPC-HDBW24', 'NVR5432-EI2' -> 'NVR54'."""
    code = re.sub(r"^DHI?-", "", (title or "").split(" / ")[0].strip()).upper()
    m = re.match(r"([A-Z]+(?:-[A-Z]+)*)-?(\d{1,2})", code)
    return m.group(1) + m.group(2) if m else code


def per_category(docs: dict, chunks: list, cats: list) -> list:
    out = []
    for c in cats:
        in_cat = [d for d in docs.values() if d["cat"] == c]
        w = [x["words"] for x in chunks if x["cat"] == c]
        out.append({
            "categorie": c,
            "fise": len(in_cat),
            "familii": len({family(d["title"]) for d in in_cat}),
            "bucati": len(w),
            "bucati_pe_fisa": round(len(w) / len(in_cat), 1) if in_cat else 0,
            "procent_bucati": round(len(w) / len(chunks), 4) if chunks else 0,
            "cuvinte_mediana": float(np.median(w)) if w else 0,
        })
    return out


def missing(docs: dict, chunks: list) -> list:
    """Missing values: câmpurile de metadate goale, pagini fără text, chunks fără vector sau fără secțiune."""
    pdfs = [d for d in docs.values() if d["source_type"] == "pdf"]
    n_chunks = Counter(c["doc"] for c in chunks)
    rows = [
        (f"documente · {label}", sum(1 for d in docs.values() if not d[field]), len(docs))
        for field, label in [("title", "titlu"), ("category", "categorie"), ("vendor", "producător"),
                             ("doc_type", "tip"), ("language", "limbă"), ("source_url", "link sursă")]
    ]
    rows += [
        ("PDF · număr de pagini", sum(1 for d in pdfs if not d["n_pages"]), len(pdfs)),
        ("PDF · scor de extragere", sum(1 for d in pdfs if not d["quality"]), len(pdfs)),
        ("PDF · pagini fără text", sum(len((d["quality"] or {}).get("empty_pages") or []) for d in pdfs),
         sum(d["n_pages"] or 0 for d in pdfs)),
        ("documente fără chunks", sum(1 for i in docs if not n_chunks[i]), len(docs)),
        ("chunks · embedding", sum(1 for c in chunks if c["embedding"] is None), len(chunks)),
        ("chunks · secțiune", sum(1 for c in chunks if not c["section"].strip()), len(chunks)),
    ]
    return [{"camp": name, "lipsa": n, "din": total} for name, n, total in rows]


def quality(docs: dict) -> dict:
    """Scorul de extragere al PDF-urilor (ce parte din cuvintele PDF-ului a ajuns în text), pe trepte."""
    cov = [d["quality"]["coverage"] for d in docs.values() if d["quality"] and d["quality"].get("coverage") is not None]
    bands = [("≥ 99%", 0.99, float("inf")), ("97–99%", QUALITY_OK, 0.99), ("90–97%", 0.90, QUALITY_OK), ("< 90%", 0, 0.90)]
    return {
        "documente": len(cov),
        "mediana": float(np.median(cov)) if cov else None,
        "trepte": [{"treapta": name, "documente": sum(1 for v in cov if lo <= v < hi)} for name, lo, hi in bands],
    }


def _box(values: list) -> dict:
    q = np.percentile(values, [0, 25, 50, 75, 100])
    return {"min": float(q[0]), "q1": float(q[1]), "mediana": float(q[2]), "q3": float(q[3]), "max": float(q[4]),
            "medie": float(np.mean(values)), "n": len(values)}


def lengths(chunks: list, cats: list) -> dict:
    """Histograma lungimii chunk-urilor (pași de 10 cuvinte) și cele cinci valori ale unui box plot pe categorie."""
    if not chunks:
        return {"pas": 10, "histograma": [], "pe_categorie": []}
    w = [c["words"] for c in chunks]
    step = 10
    counts = Counter(v // step for v in w)
    return {
        "pas": step,
        "histograma": [{"de_la": b * step, "bucati": counts.get(b, 0)} for b in range(max(w) // step + 1)],
        "pe_categorie": [{"categorie": c, **_box([x["words"] for x in chunks if x["cat"] == c])}
                         for c in cats if any(x["cat"] == c for x in chunks)],
    }


def _cells(line: str) -> list[str]:
    s = line.strip()
    s = s[1:] if s.startswith("|") else s
    s = s[:-1] if s.endswith("|") else s
    return [c.strip() for c in s.split("|")]


def table_labels(text: str) -> set[str]:
    """Etichetele rândurilor |etichetă|valoare| (ca scripts/variante_bucati.randuri_tabel)."""
    out = set()
    for line in text.splitlines():
        if not line.startswith("|") or set(line.strip()) <= set("|-: "):
            continue
        c = _cells(line)
        if len(c) >= 2 and c[0] and c[1] and not any(c[2:]):
            out.add(c[0])
    return out


def labels(docs: dict, chunks: list, cats: list) -> list:
    """Ce parte din fișele fiecărei categorii au o anumită etichetă în tabele: „missing values” ale fișelor."""
    by_doc = defaultdict(set)
    for c in chunks:
        by_doc[c["doc"]] |= table_labels(c["text"])
    n_docs = Counter(d["cat"] for d in docs.values())
    share = defaultdict(dict)                         # eticheta -> categorie -> parte din fișe
    for c in cats:
        count = Counter(lab for i, labs in by_doc.items() if docs[i]["cat"] == c for lab in labs)
        for lab, n in count.items():
            share[lab][c] = n / n_docs[c]
    chosen = []
    for c in cats:
        top = sorted((lab for lab in share if c in share[lab]), key=lambda lab: (-share[lab][c], lab))
        chosen += [lab for lab in top[:LABELS_PER_CATEGORY] if lab not in chosen]
    return [{"eticheta": lab, "parte": {c: round(share[lab].get(c, 0), 3) for c in cats}} for lab in chosen]


def _tokens(text: str) -> list[str]:
    text = "".join(ch for ch in unicodedata.normalize("NFKD", text) if not unicodedata.combining(ch)).lower()
    return [t for t in TOKEN.findall(text) if t not in ENGLISH_STOP_WORDS]


def distinctive_words(chunks: list, cats: list, min_df: int = 5) -> list:
    """Cuvintele cele mai specifice fiecărei categorii: chi² pe TF-IDF, doar cuvintele mai dese în categorie."""
    if len(cats) < 2 or not chunks:
        return []
    toks = [_tokens(c["text"]) for c in chunks]
    df = Counter(t for ts in toks for t in set(ts))
    vocab = sorted(t for t, n in df.items() if n >= min_df)
    if not vocab:
        return []
    index = {t: i for i, t in enumerate(vocab)}
    X = np.zeros((len(chunks), len(vocab)))
    for r, ts in enumerate(toks):
        for t, n in Counter(ts).items():
            if t in index:
                X[r, index[t]] = n
    n = len(chunks)
    idf = np.log((1 + n) / (1 + np.array([df[t] for t in vocab]))) + 1      # TfidfVectorizer, smooth_idf=True
    X *= idf
    X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)        # normalizare L2 pe rând
    labels_ = np.array([c["cat"] for c in chunks])
    total = X.sum(axis=0)
    out = []
    for c in cats:
        y = labels_ == c
        if not y.any() or y.all():
            continue
        # chi² ca în sklearn.feature_selection.chi2, pentru cele două clase: în categorie / în afara ei
        observed = np.vstack([X[~y].sum(axis=0), X[y].sum(axis=0)])
        expected = np.outer([1 - y.mean(), y.mean()], total)
        with np.errstate(divide="ignore", invalid="ignore"):
            score = np.nansum((observed - expected) ** 2 / expected, axis=0)
        score = np.where(X[y].mean(axis=0) > X[~y].mean(axis=0), score, 0)
        top = [i for i in np.argsort(-score)[:WORDS_PER_CATEGORY] if score[i] > 0]
        out.append({"categorie": c, "cuvinte": [{"cuvant": vocab[i], "scor": round(float(score[i]), 2)} for i in top]})
    return out


def pca(docs: dict, chunks: list, cats: list) -> dict | None:
    """Proiecția vectorilor bge-m3 (1.024 de numere) pe primele două componente principale."""
    rows = [c for c in chunks if c["embedding"] is not None]
    if len(rows) < 3:
        return None
    # pgvector întoarce obiecte Vector (sau numpy, după versiune)
    V = np.asarray([e.to_numpy() if hasattr(e := c["embedding"], "to_numpy") else e for c in rows], dtype=np.float64)
    Vc = V - V.mean(axis=0)
    _, sv, Vt = np.linalg.svd(Vc, full_matrices=False)
    P = Vc @ Vt[:2].T
    var = sv ** 2 / (sv ** 2).sum()
    doc_ids = sorted({c["doc"] for c in rows})
    doc_index = {d: i for i, d in enumerate(doc_ids)}
    cat_index = {c: i for i, c in enumerate(cats)}
    return {
        "varianta": [round(float(v), 4) for v in var[:2]],
        "titluri": [docs[d]["title"] or f"document {d}" for d in doc_ids],
        # un punct: [x, y, indexul categoriei, indexul titlului, secțiunea]
        "puncte": [[round(float(x), 4), round(float(y), 4), cat_index[c["cat"]], doc_index[c["doc"]], c["section"][:80]]
                   for (x, y), c in zip(P, rows)],
    }

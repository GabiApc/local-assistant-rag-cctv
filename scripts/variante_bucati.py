"""Variante de împărțire în chunks, comparate pe tot corpusul (criteriile „Preprocesare” și „Comparație”).

Variantele:
  V0 fereastră fixă   text.split(), 120 de cuvinte, 20 suprapuse; tăietura cade oriunde
  V1 v6               aplicația înainte de grupele de tabel (copie fidelă, mai jos: make_chunks_v6)
  V2 v7               aplicația de acum: backend/app/ingestion/chunking.py (make_chunks)
  V3 un chunk/grupă   v7 cu min_words = 20: fiecare grupă de tabel devine chunk separată

Măsurători:
  structură   numărul de chunks, tokeni bge-m3, chunks foarte mici, text repetat, rânduri de tabel rupte
  regăsire    întrebări generate automat din tabelele fișelor („NVR4208-EI Power Consumption”, răspuns
              cunoscut: „<10 W(without HDD)”). Căutăm ca aplicația (backend/app/retrieval.py): BM25 pe
              context + text, bge-m3 pe "context\\ntext", hibrid = RRF între cele două (30 de candidați
              din fiecare, maxim 3 chunks din aceeași fișă). O întrebare e nimerită dacă chunk-ul găsit e
              din fișa corectă și conține valoarea întreagă.
              Metrici: Hit@1, Hit@5, MRR@10 și „în buget”: răspunsul apare înainte să adunăm BUGET tokeni
              de chunks. Hit@5 singur avantajează chunk-urile mari (5 chunks mari acoperă aproape toată fișa),
              de aceea comparăm variantele și la același buget de tokeni în prompt.

Limita testului: întrebările sunt în engleză și folosesc eticheta exactă din tabel, deci avantajează BM25.
Întrebările în română, scrise și verificate de om, vin în evaluarea căutării (notebook-ul 03).

Rulare (din rădăcina proiectului, cu venv activ și Ollama pornit: docker compose up -d):
    python scripts/variante_bucati.py
Rezultat: reports/bucati/{structura,regasire,intrebari}.* ; embeddings păstrate în data/cache/embed/.
Corpusul vine din data/extracted/corpus_curatat.json (salvat de notebook-ul 01).
"""
import hashlib
import json
import pickle
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.ingestion.chunking import (HEADING, Block, Chunk, _clean_heading, _is_table_title,  # noqa: E402
                                    _overlap_tail, _split_big, count_words, make_chunks, make_context)
from app.retrieval import RRF_K, tokenize  # noqa: E402

DATA = ROOT / "data"
OUT = ROOT / "reports" / "bucati"
CORPUS = DATA / "extracted" / "corpus_curatat.json"
OLLAMA = "http://localhost:11435"
BUGET = 1500          # tokeni de chunks în prompt (~4 chunks medii la v6; 5 chunks mari ar fi ~3.300)
CANDIDATI = 30        # ca settings.rag_candidates
MAX_PER_FISA = 3      # ca settings.rag_max_per_doc


# ---------------------------------------------------------------- variantele

def fereastra_fixa(pages, marime: int = 120, suprapunere: int = 20) -> list[Chunk]:
    """V0: o fereastră fixă de cuvinte pe tot textul documentului (fără pagină, fără secțiune)."""
    cuvinte = "\n\n".join(t for _, t in pages).split()
    pas = marime - suprapunere
    return [Chunk(" ".join(cuvinte[i:i + marime]), None, None, None)
            for i in range(0, max(len(cuvinte) - suprapunere, 1), pas)]


def _split_blocks_v6(pages) -> list[Block]:
    """split_blocks din CHUNKING_VERSION = 6: fără grupe de tabel, fără titluri îngroșate sau scurte."""
    raw_blocks = []
    for page, text in pages:
        for raw in re.split(r"\n\s*\n", text):
            lines = raw.strip().splitlines()
            headings = []
            while lines and (m := HEADING.match(lines[0].strip())):
                headings.append(_clean_heading(m.group(1)))
                lines = lines[1:]
            raw_blocks.append((page, headings, "\n".join(lines).strip()))
    blocks, section = [], None
    for i, (page, headings, body) in enumerate(raw_blocks):
        for h in headings:
            section = h or section
        if not body:
            continue
        next_body = next((b for _, _, b in raw_blocks[i + 1:] if b), None)
        if _is_table_title(body, next_body):
            section = _clean_heading(body)
            continue
        blocks.append(Block(page, section, body))
    return blocks


def make_chunks_v6(pages, max_words: int = 250, overlap_words: int = 50, min_words: int = 60) -> list[Chunk]:
    """make_chunks din CHUNKING_VERSION = 6 (copie fidelă: 1.359 de chunks pe cele 202 fișe)."""
    blocks = [b for blk in _split_blocks_v6(pages) for b in _split_big(blk, max_words)]
    chunks: list[Chunk] = []
    cur: list[Block] = []

    def flush():
        if not cur:
            return
        sections = list(dict.fromkeys(b.section for b in cur if b.section))
        pages_ = [b.page for b in cur if b.page is not None]
        chunks.append(Chunk("\n\n".join(b.text for b in cur), " · ".join(sections[:3]) or None,
                            min(pages_) if pages_ else None, max(pages_) if pages_ else None))

    for b in blocks:
        cur_words = sum(x.words for x in cur)
        new_section = bool(cur) and b.section != cur[-1].section
        if cur and (cur_words + b.words > max_words or (new_section and cur_words >= min_words)):
            flush()
            tail = _overlap_tail(cur[-1], overlap_words) if not new_section else None
            cur = [tail] if tail and tail.words + b.words <= max_words + overlap_words else []
        cur.append(b)
    flush()
    if (len(chunks) >= 2 and chunks[-1].n_words < min_words // 2
            and chunks[-2].n_words + chunks[-1].n_words <= max_words + overlap_words):
        last, prev = chunks.pop(), chunks[-1]
        prev.text += "\n\n" + last.text
        ps = [p for p in (prev.page_start, prev.page_end, last.page_start, last.page_end) if p is not None]
        prev.page_start, prev.page_end = (min(ps), max(ps)) if ps else (None, None)
    return chunks


VARIANTE = {
    "V0 fereastră fixă": fereastra_fixa,
    "V1 v6": make_chunks_v6,
    "V2 v7 (aplicația)": make_chunks,
    "V3 o bucată/grupă": lambda p: make_chunks(p, min_words=20),
}


# ---------------------------------------------------------------- corpusul și rândurile de tabel

def incarca_corpus() -> dict:
    if not CORPUS.exists():
        raise SystemExit("Lipsește data/extracted/corpus_curatat.json: rulează întâi notebook-ul 01.")
    corpus = json.loads(CORPUS.read_text(encoding="utf-8"))
    return {u: {**d, "pages": [tuple(p) for p in d["pages"]]} for u, d in corpus.items()}


def _celule(line: str) -> list[str]:
    s = line.strip()
    s = s[1:] if s.startswith("|") else s
    s = s[:-1] if s.endswith("|") else s
    return [c.strip() for c in s.split("|")]


def randuri_tabel(pages) -> list[tuple[str, str, str]]:
    """Rândurile |etichetă|valoare| ale unei fișe: [(etichetă, valoare, rândul întreg)]."""
    out = []
    for _, t in pages:
        for line in t.splitlines():
            if not line.startswith("|") or set(line.strip()) <= set("|-: "):
                continue
            c = _celule(line)
            if len(c) >= 2 and c[0] and c[1] and not any(c[2:]):
                out.append((c[0], c[1], line))
    return out


norm = lambda s: re.sub(r"\s+", " ", s).strip().lower()


def cod_model(title: str) -> str:
    """'DH-IPC-HFW2449T-ZAS-IL' -> 'IPC-HFW2449T-ZAS-IL' (cum l-ar scrie un utilizator)."""
    return re.sub(r"^DHI?-", "", title.split(" / ")[0].strip())


def genereaza_intrebari(corpus: dict, pe_categorie: int = 250, seed: int = 0) -> list[dict]:
    """Întrebări „<cod model> <etichetă>”, cu valoarea din tabel ca răspuns.

    Păstrăm doar rândurile cu un răspuns verificabil: valoarea are o cifră și cel puțin 3 caractere,
    eticheta are 1-8 cuvinte și apare o singură dată în fișă. Luăm pe rând câte o întrebare din
    fiecare fișă a categoriei (amestecate), ca să nu domine fișele cu tabele lungi.
    """
    rng = random.Random(seed)
    intrebari = []
    for cat in sorted({d["category"] for d in corpus.values()}):
        cand = {}
        for u, d in corpus.items():
            if d["category"] != cat:
                continue
            rows = randuri_tabel(d["pages"])
            etichete = [r[0] for r in rows]
            cand[u] = [(e, v) for e, v, _ in rows
                       if e[:1].isalpha() and 1 <= len(e.split()) <= 8 and re.search(r"\d", v)
                       and len(v) >= 3 and etichete.count(e) == 1]
        ordine = sorted(cand)
        rng.shuffle(ordine)
        for u in ordine:
            rng.shuffle(cand[u])
        ales, i = [], 0
        while len(ales) < pe_categorie and any(cand.values()):
            u = ordine[i % len(ordine)]
            if cand[u]:
                e, v = cand[u].pop()
                ales.append({"categorie": cat, "uri": u, "eticheta": e, "valoare": v,
                             "intrebare": f"{cod_model(corpus[u]['title'])} {e}"})
            i += 1
        intrebari += ales
    return intrebari


# ---------------------------------------------------------------- embeddings și tokeni

class Embedder:
    """bge-m3 prin Ollama, cu cache pe disc (data/cache/embed/bge-m3.pkl): a doua rulare e instantanee."""

    def __init__(self, model: str = "bge-m3"):
        self.model, self.path = model, DATA / "cache" / "embed" / f"{model}.pkl"
        self.cache = pickle.loads(self.path.read_bytes()) if self.path.exists() else {}

    def _key(self, t: str) -> str:
        return hashlib.sha1(f"{self.model}|{t}".encode()).hexdigest()

    def __call__(self, texts: list[str]) -> np.ndarray:
        import httpx
        todo = list(dict.fromkeys(t for t in texts if self._key(t) not in self.cache))
        for i in range(0, len(todo), 32):
            r = httpx.post(f"{OLLAMA}/api/embed", json={"model": self.model, "input": todo[i:i + 32]}, timeout=600)
            r.raise_for_status()
            for t, v in zip(todo[i:i + 32], r.json()["embeddings"]):
                self.cache[self._key(t)] = np.asarray(v, dtype=np.float32)
        if todo:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_bytes(pickle.dumps(self.cache))
        m = np.stack([self.cache[self._key(t)] for t in texts])
        return m / np.linalg.norm(m, axis=1, keepdims=True)      # lungime 1: produsul scalar = cosinus


_tok = None


def n_tokeni(text: str) -> int:
    """Tokenii bge-m3 (tokenizer-ul exact al modelului, descărcat o dată de pe Hugging Face)."""
    global _tok
    if _tok is None:
        from tokenizers import Tokenizer
        _tok = Tokenizer.from_pretrained("BAAI/bge-m3")
    return len(_tok.encode(text).ids)


# ---------------------------------------------------------------- măsurători

def bucati(corpus: dict, fn) -> list[tuple[str, str, Chunk]]:
    """Toate chunk-urile corpusului: (uri, context, chunk). Contextul e cel din aplicație."""
    return [(u, make_context(d["title"], c.section, d["vendor"]), c)
            for u, d in corpus.items() for c in fn(d["pages"])]


def structura(corpus: dict, ch: list) -> dict:
    tok = np.array([n_tokeni(f"{ctx}\n{c.text}") for _, ctx, c in ch])
    cuv = np.array([c.n_words for _, _, c in ch])
    total = sum(count_words("\n".join(t for _, t in d["pages"])) for d in corpus.values())
    pe_fisa = defaultdict(list)
    for u, _, c in ch:
        pe_fisa[u].append(norm(c.text))
    rupte = sum(not any(norm(line) in t for t in pe_fisa[u])
                for u, d in corpus.items() for _, _, line in randuri_tabel(d["pages"]))
    return {"bucăți": len(ch), "cuvinte mediană": int(np.median(cuv)),
            "tokeni mediană": int(np.median(tok)), "tokeni p95": int(np.percentile(tok, 95)),
            "tokeni max": int(tok.max()), "bucăți < 40 cuvinte": int((cuv < 40).sum()),
            "text repetat": round(cuv.sum() / total - 1, 3), "rânduri de tabel rupte": rupte}


def regasire(ch: list, intrebari: list[dict], emb: Embedder, max_per_fisa: int = MAX_PER_FISA,
             buget: int = BUGET) -> pd.DataFrame:
    """Un rând pe întrebare × strategie (bm25 / dense / hibrid), cu locul răspunsului corect."""
    from rank_bm25 import BM25Okapi
    intrari = [f"{ctx}\n{c.text}" for _, ctx, c in ch]
    tok = [n_tokeni(x) for x in intrari]
    uris = [u for u, _, _ in ch]
    texte = [norm(c.text) for _, _, c in ch]
    bm25 = BM25Okapi([tokenize(f"{ctx} {c.text}") for _, ctx, c in ch])
    vec, qvec = emb(intrari), emb([q["intrebare"] for q in intrebari])
    rows = []
    for qi, q in enumerate(intrebari):
        bun = lambda i: uris[i] == q["uri"] and norm(q["valoare"]) in texte[i]
        bm = [int(i) for i in np.argsort(-bm25.get_scores(tokenize(q["intrebare"])))[:CANDIDATI]]
        de = [int(i) for i in np.argsort(-(vec @ qvec[qi]))[:CANDIDATI]]
        puncte = defaultdict(float)                     # RRF, ca retrieval.rrf
        for lista in (de, bm):
            for loc, i in enumerate(lista):
                puncte[i] += 1 / (RRF_K + loc)
        luate, hi = defaultdict(int), []
        for i in sorted(puncte, key=lambda i: -puncte[i]):
            if max_per_fisa <= 0 or luate[uris[i]] < max_per_fisa:
                luate[uris[i]] += 1
                hi.append(i)
        for strat, lista in [("bm25", bm), ("dense", de), ("hibrid", hi)]:
            loc = next((r for r, i in enumerate(lista[:10], 1) if bun(i)), None)
            cheltuit, in_buget = 0, False
            for i in lista:
                cheltuit += tok[i]
                if cheltuit > buget:
                    break
                if bun(i):
                    in_buget = True
                    break
            rows.append({"q": qi, "categorie": q["categorie"], "căutare": strat, "loc": loc,
                         "Hit@1": loc == 1, "Hit@5": bool(loc and loc <= 5), "MRR@10": 1 / loc if loc else 0.0,
                         f"în {buget} tokeni": in_buget, "fișa corectă @1": uris[lista[0]] == q["uri"]})
    return pd.DataFrame(rows)


METRICI = ["Hit@1", "Hit@5", "MRR@10", f"în {BUGET} tokeni", "fișa corectă @1"]


def diferenta(R: pd.DataFrame, a: str, b: str, metrica: str, cautare: str = "hibrid",
              max_per_fisa: int = MAX_PER_FISA, n: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Diferența b - a pe aceleași întrebări, cu interval de încredere 95% (bootstrap pe perechi).

    Tragem de n ori, cu întoarcere, 1.000 de întrebări din cele 1.000 și recalculăm diferența.
    Dacă intervalul nu conține 0, diferența nu e doar norocul eșantionului de întrebări."""
    sel = lambda v: (R[(R["variantă"] == v) & (R["căutare"] == cautare) & (R["max_per_fisa"] == max_per_fisa)]
                     .sort_values("q")[metrica].astype(float).to_numpy())
    d = sel(b) - sel(a)
    rng = np.random.default_rng(seed)
    boot = d[rng.integers(0, len(d), size=(n, len(d)))].mean(axis=1)
    return d.mean(), *np.percentile(boot, [2.5, 97.5])


def main():
    corpus, emb = incarca_corpus(), Embedder()
    intrebari = genereaza_intrebari(corpus)
    print(f"{len(corpus)} fișe, {len(intrebari)} întrebări (ex: {intrebari[0]['intrebare']!r} -> {intrebari[0]['valoare']!r})")
    S, R = [], []
    for nume, fn in VARIANTE.items():
        ch = bucati(corpus, fn)
        S.append({"variantă": nume, **structura(corpus, ch)})
        for cap in (MAX_PER_FISA, 0):
            r = regasire(ch, intrebari, emb, max_per_fisa=cap)
            R.append(r.assign(variantă=nume, max_per_fisa=cap))
        print(f"  {nume}: {len(ch)} bucăți", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    S, R = pd.DataFrame(S), pd.concat(R, ignore_index=True)
    S.to_csv(OUT / "structura.csv", index=False)
    R.to_csv(OUT / "regasire.csv", index=False)
    (OUT / "intrebari.json").write_text(json.dumps(intrebari, ensure_ascii=False, indent=1), encoding="utf-8")
    pd.set_option("display.width", 250, "display.max_columns", 20)
    print("\n", S.to_string(index=False))
    rez = (R[R.max_per_fisa == MAX_PER_FISA].groupby(["variantă", "căutare"], sort=False)[METRICI].mean().round(3))
    print("\n", rez.to_string())
    print(f"\nhibrid, diferența față de V1 v6 (interval 95%), cu și fără limita de {MAX_PER_FISA} bucăți/fișă:")
    for cap in (MAX_PER_FISA, 0):
        for v in [x for x in VARIANTE if x != "V1 v6"]:
            for m in ["MRR@10", f"în {BUGET} tokeni"]:
                d, lo, hi = diferenta(R, "V1 v6", v, m, max_per_fisa=cap)
                print(f"  limită={cap}  {v:20} {m:15} {d:+.3f}  [{lo:+.3f}, {hi:+.3f}]")


if __name__ == "__main__":
    main()

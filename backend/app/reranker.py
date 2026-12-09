"""Reranking-ul candidaților cu un cross-encoder (serviciul `reranker` din docker compose).

Căutarea hibridă (retrieval.py) găsește candidații repede, dar fiecare listă vede întrebarea și chunk-ul separat:
dense compară doi vectori calculați independent, BM25 numără cuvinte comune. Un cross-encoder
(bge-reranker-v2-m3, multilingv) citește întrebarea ȘI chunk-ul împreună și dă un scor de relevanță pentru
pereche, deci vede că „cât consumă” se potrivește cu rândul „Power Consumption” chiar dacă nu au cuvinte comune.
E prea lent pentru toate cele 1.750 de chunks, dar pe 20 de candidați durează ~0,4 s pe GPU.

Modelul e servit de llama.cpp (Ollama nu are endpoint de rerank): POST /v1/rerank
{"model", "query", "documents": [...]} -> {"results": [{"index", "relevance_score"}, ...]}.
Scorul e brut (logit): mai mare = mai relevant; doar ordinea contează, nu valoarea.
"""
import httpx

from .config import settings

# Timeout scurt: dacă serviciul nu răspunde, căutarea continuă cu ordinea RRF (vezi retrieval._rerank)
client = httpx.AsyncClient(base_url=settings.rerank_url or "http://localhost",
                           timeout=httpx.Timeout(connect=2.0, read=15.0, write=10.0, pool=5.0))


def enabled() -> bool:
    return bool(settings.rerank_url) and settings.rerank_candidates > 0


def document(context: str | None, text: str) -> str:
    """Textul unui chunk pentru reranker: contextul („titlu (marcă) · secțiune”) și textul, ca la embeddings.
    Aceeași formă ca în scripts/evaluare_reranker.py, unde s-a măsurat."""
    return f"{context or ''}\n{text}"


async def scores(query: str, documents: list[str]) -> list[float]:
    """Scorul de relevanță al fiecărui document pentru întrebare, în ordinea documentelor."""
    r = await client.post("/v1/rerank", json={"model": settings.rerank_model, "query": query,
                                              "documents": documents, "top_n": len(documents)})
    r.raise_for_status()
    out: list[float | None] = [None] * len(documents)
    for res in r.json()["results"]:
        out[res["index"]] = float(res["relevance_score"])
    if None in out:
        raise ValueError("rerankerul nu a dat scor pentru toate documentele")
    return out

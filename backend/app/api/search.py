"""GET /api/search: căutarea singură, fără LLM. Pentru testare, evaluare și depanare.

Exemplu: /api/search?q=ce rază IR are camera Dahua&strategy=hybrid&k=5
La hybrid, rezultatele sunt reordonate de reranker (scorul = scorul rerankerului); &rerank=false dă ordinea RRF.
"""
from fastapi import APIRouter, HTTPException, Query

from .. import retrieval

router = APIRouter()


@router.get("/search")
async def search(
    q: str = Query(min_length=1, max_length=2000, description="întrebarea"),
    strategy: str = Query("hybrid", description="dense / bm25 / fts / hybrid"),
    k: int = Query(5, ge=1, le=50),
    category: str | None = Query(None, description="filtru pe categorie (ex: camere)"),
    rerank: bool = Query(True, description="la hybrid: reranking cu bge-reranker-v2-m3 (false = ordinea RRF)"),
):
    if strategy not in retrieval.STRATEGIES:
        raise HTTPException(400, f"strategie necunoscută; alege din {retrieval.STRATEGIES}")
    trace: dict = {}
    hits = await retrieval.search(q, k=k, strategy=strategy, category=category, trace=trace,
                                  rerank=None if rerank else False)
    return {"query": q, "strategy": strategy, "k": k, "category": category,
            "reranked": "rerank_ms" in trace, "hits": [h.to_dict() for h in hits]}

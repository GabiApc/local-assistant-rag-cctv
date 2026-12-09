"""Setările aplicației, citite din variabile de mediu.

Valorile implicite permit rularea scripturilor direct de pe Windows,
conectate la serviciile din docker compose (db pe 5432, ollama pe 11435, reranker pe 8090).
În container, docker-compose.yml suprascrie DATABASE_URL, OLLAMA_URL și RERANK_URL.
"""
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    database_url: str = "postgresql://rag:rag@localhost:5432/rag"
    ollama_url: str = "http://localhost:11435"

    # qwen3.5:9b din 2026-12-06 (înainte qwen3.5:4b); comparația dintre ele: notebooks/04_evaluare_raspunsuri.ipynb
    llm_model: str = "qwen3.5:9b"
    embed_model: str = "bge-m3"
    embed_dim: int = 1024

    llm_temperature: float = 0.0
    llm_num_ctx: int = 8192
    llm_think: bool = False

    # classic / lines / columns / layout (vezi ingestion/extract.py). "columns" a câștigat pe cele
    # 212 fișe: 99,6% din cuvinte, nicio fișă sub 97% (scripts/evaluare_extragere.py)
    pdf_engine: str = "columns"

    # Căutare (vezi retrieval.py)
    rag_strategy: str = "hybrid"         # dense / bm25 / fts / hybrid
    rag_k: int = 5                       # câte chunks intră în prompt
    rag_candidates: int = 30             # la hybrid: câți candidați ia din fiecare listă înainte de RRF
    # Valorile de mai jos vin din evaluarea căutării (notebooks/03_evaluare_cautare.ipynb, secțiunea 5):
    # pe întrebările în română, BM25 vede aproape doar codul modelului și, cu vot egal în RRF, împingea
    # în jos chunk-ul bun găsit de dense (MRR 0,52 -> 0,68 cu valorile de acum)
    rag_max_per_doc: int = 0             # la hybrid: câte chunks din același document, maxim (0 = oricâte)
    rag_bm25_weight: float = 0.25        # la hybrid: greutatea listei BM25 în RRF (lista dense are 1)
    bm25_k1: float = 0.5                 # BM25: cât contează repetarea unui cuvânt (implicit 1,5)
    bm25_b: float = 0.3                  # BM25: cât sunt favorizate chunk-urile scurte (implicit 0,75)
    # Reranking-ul (reranker, vezi reranker.py): la hybrid, primii rerank_candidates candidați după RRF sunt citiți
    # împreună cu întrebarea de un cross-encoder și puși în ordinea relevanței. Măsurat în scripts/evaluare_reranker.py:
    # MRR 0,68 -> 0,79 pe întrebările în română, 0,82 -> 0,91 pe cele 1.000 în engleză; 20 sau 30 de candidați dau
    # același rezultat. rerank_url gol = fără reranker (rămâne ordinea RRF, ca și când serviciul nu răspunde).
    rerank_url: str = "http://localhost:8090"
    rerank_model: str = "bge-reranker-v2-m3-Q8_0"
    rerank_candidates: int = 20

    data_dir: str = "/data"
    reports_dir: str = "/reports"
    models_dir: str = "/models"


settings = Settings()

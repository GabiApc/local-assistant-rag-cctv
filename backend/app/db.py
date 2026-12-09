"""Conexiunea la PostgreSQL: un pool de conexiuni async, cu suport pgvector."""
from psycopg_pool import AsyncConnectionPool
from pgvector.psycopg import register_vector_async

from .config import settings


async def _configure(conn):
    # permite trimiterea/primirea vectorilor ca liste/numpy direct în query-uri
    await register_vector_async(conn)


pool = AsyncConnectionPool(
    settings.database_url,
    min_size=1,
    max_size=10,
    open=False,            # se deschide în lifespan-ul aplicației (main.py)
    configure=_configure,
)

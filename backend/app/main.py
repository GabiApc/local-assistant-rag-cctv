"""Punctul de intrare al API-ului. Pornire: uvicorn app.main:app"""
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from . import llm
from .api import chat, documents, evaluation, feedback, files, health, search
from .db import pool


@asynccontextmanager
async def lifespan(app: FastAPI):
    await pool.open()          # conexiunile la Postgres se deschid la pornire...
    yield
    await pool.close()         # ...și se închid la oprire
    await llm.client.aclose()


app = FastAPI(title="Kemi · RAG CCTV & Securitate", version="0.1.0", lifespan=lifespan)

# Permite apeluri din frontend-ul React rulat cu `npm run dev` (Vite, port 5173)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health.router, prefix="/api", tags=["health"])
app.include_router(chat.router, prefix="/api", tags=["chat"])
app.include_router(feedback.router, prefix="/api", tags=["chat"])
app.include_router(search.router, prefix="/api", tags=["search"])
app.include_router(files.router, prefix="/api", tags=["files"])
app.include_router(documents.router, prefix="/api", tags=["documents"])
app.include_router(evaluation.router, prefix="/api", tags=["evaluation"])

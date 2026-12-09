"""Client pentru Ollama: embeddings și chat (cu streaming).

Documentația API: https://github.com/ollama/ollama/blob/main/docs/api.md
"""
import json
from collections.abc import AsyncIterator

import httpx

from .config import settings

# Un singur client HTTP pentru toată aplicația (refolosește conexiunile).
# Fără timeout de citire: prima cerere poate aștepta încărcarea modelului în VRAM.
client = httpx.AsyncClient(
    base_url=settings.ollama_url,
    timeout=httpx.Timeout(connect=10.0, read=None, write=60.0, pool=10.0),
)


async def list_models() -> list[str]:
    """Numele modelelor descărcate în Ollama."""
    r = await client.get("/api/tags")
    r.raise_for_status()
    return [m["name"] for m in r.json().get("models", [])]


async def embed(texts: list[str]) -> list[list[float]]:
    """Transformă o listă de texte în vectori (câte unul pentru fiecare text)."""
    r = await client.post("/api/embed", json={"model": settings.embed_model, "input": texts})
    r.raise_for_status()
    return r.json()["embeddings"]


async def chat_stream(messages: list[dict], stats: dict | None = None) -> AsyncIterator[str]:
    """Trimite conversația la LLM și întoarce răspunsul chunk cu chunk (token cu token).
    stats (opțional): la final primește cifrele trimise de Ollama: tokeni în prompt, tokeni generați,
    durata generării și a încărcării modelului (ms)."""
    payload = {
        "model": settings.llm_model,
        "messages": messages,
        "stream": True,
        "think": settings.llm_think,
        "options": {
            "temperature": settings.llm_temperature,
            "num_ctx": settings.llm_num_ctx,
        },
    }
    async with client.stream("POST", "/api/chat", json=payload) as r:
        if r.status_code != 200:
            detail = (await r.aread()).decode(errors="replace")
            raise RuntimeError(f"Ollama a răspuns {r.status_code}: {detail}")
        # Ollama trimite câte un obiect JSON pe fiecare linie
        async for line in r.aiter_lines():
            if not line:
                continue
            data = json.loads(line)
            if "error" in data:
                raise RuntimeError(data["error"])
            token = data.get("message", {}).get("content", "")
            if token:
                yield token
            if data.get("done"):
                if stats is not None:
                    ms = lambda key: round(data.get(key, 0) / 1e6)   # Ollama dă duratele în nanosecunde
                    stats.update(prompt_tokens=data.get("prompt_eval_count"), output_tokens=data.get("eval_count"),
                                 prompt_ms=ms("prompt_eval_duration"), output_ms=ms("eval_duration"),
                                 load_ms=ms("load_duration"))
                break

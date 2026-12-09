"""Încarcă documentele în baza de date (extragere -> curățare -> chunks -> embeddings).

Rulare (în containerul backend):
    docker compose exec backend python -m app.ingestion                         # tot manifestul
    docker compose exec backend python -m app.ingestion pdfs/camere/fisa.pdf    # doar anumite documente
    docker compose exec backend python -m app.ingestion --only hikvision --force

Un document dat direct, care nu e în manifest, primește categoria din folder
(pdfs/camere/... -> camere). Pentru proiectul final, toate documentele trebuie să fie
în manifest (vezi: python -m app.ingestion.scan).
"""
import argparse
import asyncio
import time
from pathlib import Path

from ..config import settings
from ..db import pool
from .manifest import entry_from_uri, read_manifest
from .pipeline import ingest_entry, rebuild_boilerplate


async def main():
    p = argparse.ArgumentParser(description="Ingestie documente în PostgreSQL + pgvector")
    p.add_argument("targets", nargs="*", help="cale PDF relativă la data/raw/ sau URL (implicit: tot manifestul)")
    p.add_argument("--manifest", default=str(Path(settings.data_dir) / "manifest.csv"))
    p.add_argument("--only", help="din manifest, doar intrările al căror uri conține acest text")
    p.add_argument("--max-words", type=int, default=250, help="mărimea maximă a unei bucăți (cuvinte)")
    p.add_argument("--overlap", type=int, default=50, help="suprapunerea maximă (cuvinte), 0 = fără")
    p.add_argument("--force", action="store_true", help="reîncarcă și documentele neschimbate")
    args = p.parse_args()

    manifest = {e.uri: e for e in read_manifest(Path(args.manifest))}
    if args.targets:
        # documente date direct: folosim rândul din manifest dacă există, altfel o intrare minimă
        entries = [manifest.get(t) or entry_from_uri(t) for t in args.targets]
    else:
        entries = list(manifest.values())
        if args.only:
            entries = [e for e in entries if args.only.lower() in e.uri.lower()]
    if not entries:
        print("Nimic de încărcat: manifestul e gol. Rulează întâi: python -m app.ingestion.scan")
        return
    print(f"{len(entries)} documente de procesat")

    full_run = not args.targets and not args.only
    if full_run:
        # paragrafele repetate se caută pe tot corpusul, înainte de încărcare: un document se
        # curăță în funcție de celelalte (vezi boilerplate.py). Prima rulare extrage tot (cache).
        t0 = time.perf_counter()
        table = await rebuild_boilerplate(entries)
        n = len(table["paragraphs"])
        print(f"paragrafe repetate în >= {table['min_docs']} documente: {n} "
              f"(data/boilerplate.json, {time.perf_counter() - t0:.0f}s)")
    else:
        table = None                                      # lista existentă, din data/boilerplate.json

    await pool.open()
    try:
        for i, e in enumerate(entries, start=1):
            t0 = time.perf_counter()
            try:
                status = await ingest_entry(e, args.max_words, args.overlap, args.force, table)
            except Exception as ex:                       # un document stricat nu oprește restul
                status = f"EROARE: {type(ex).__name__}: {ex}"
            print(f"[{i}/{len(entries)}] {e.uri} -> {status} ({time.perf_counter() - t0:.1f}s)")

        # Manifestul e sursa de adevăr: la o rulare completă, documentele din bază care nu mai
        # sunt în manifest (șterse sau mutate în alt folder) se șterg, cu tot cu chunk-urile lor.
        if full_run:
            async with pool.connection() as conn:
                removed = await (await conn.execute(
                    "DELETE FROM documents WHERE NOT (uri = ANY(%s)) RETURNING uri", (list(manifest),)
                )).fetchall()
            for (uri,) in removed:
                print(f"șters din bază (nu mai e în manifest): {uri}")
    finally:
        await pool.close()


if __name__ == "__main__":
    asyncio.run(main())

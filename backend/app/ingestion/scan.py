"""Completează automat manifestul cu PDF-urile noi din data/raw/pdfs/.

Pui PDF-urile în foldere pe categorii (data/raw/pdfs/camere/, data/raw/pdfs/alarma/, ...),
apoi rulezi:
    docker compose exec backend python -m app.ingestion.scan

Pentru fiecare PDF care nu e încă în manifest se adaugă un rând cu:
  - category = numele folderului
  - title    = titlul din proprietățile PDF-ului (sau numele fișierului)
  - n_pages afișat, ca să vezi rapid ce ai adăugat
Rândurile existente nu sunt modificate. Coloanele source_url, vendor, doc_type, language
le completezi tu (source_url e necesar pentru README: de unde e luat documentul).
Paginile web se adaugă manual (un rând cu source_type = web și URL-ul în coloana uri).
"""
from pathlib import Path

import pymupdf

from ..config import settings
from .manifest import entry_from_uri, read_manifest, write_manifest


def main():
    data = Path(settings.data_dir)
    manifest_path = data / "manifest.csv"
    entries = read_manifest(manifest_path)
    known = {e.uri for e in entries}

    added = 0
    for pdf in sorted((data / "raw" / "pdfs").rglob("*.pdf")):
        uri = pdf.relative_to(data / "raw").as_posix()          # ex: pdfs/camere/fisa.pdf
        if uri in known:
            continue
        e = entry_from_uri(uri)
        try:
            with pymupdf.open(pdf) as doc:
                meta_title = ((doc.metadata or {}).get("title") or "").strip()
                pages = doc.page_count
            e.title = meta_title if len(meta_title) > 3 else pdf.stem
        except Exception as ex:
            print(f"  ! {uri}: nu pot deschide PDF-ul ({ex}), îl sar")
            continue
        entries.append(e)
        added += 1
        print(f"  + {uri}  [categorie: {e.category or '-'}, {pages} pagini]  titlu: {e.title}")

    write_manifest(manifest_path, entries)                       # rescrie și în format Excel (;)
    print(f"{added} documente noi adăugate; manifestul are acum {len(entries)} rânduri.")
    missing = [e.uri for e in entries if e.source_type == "pdf" and not (data / "raw" / e.uri).exists()]
    if missing:
        print("Atenție, în manifest dar fișierul lipsește:", *missing, sep="\n  - ")


if __name__ == "__main__":
    main()

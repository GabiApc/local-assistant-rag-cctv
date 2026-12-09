"""Adaugă în manifest documente de pe internet: pagini web SAU linkuri directe spre PDF-uri.

Rulare:
    docker compose exec backend python -m app.ingestion.add_url URL [URL ...] --category general
    docker compose exec backend python -m app.ingestion.add_url URL --category camere --doc-type fisa_tehnica --language en
    docker compose exec backend python -m app.ingestion.add_url --from-file data/linkuri_camere.txt --category camere

Pentru fiecare URL:
  - PDF (linkul de pe butonul "Download"): se descarcă în data/raw/pdfs/<categorie>/ și se
    adaugă ca document pdf, cu source_url = linkul (pentru README);
  - pagină web: se verifică că are text, se ia titlul paginii și se adaugă ca document web.
URL-urile deja existente în manifest sunt sărite. Fișierul --from-file: un URL pe rând;
rândurile goale și cele care încep cu # sunt ignorate.
"""
import argparse
import re
from pathlib import Path
from urllib.parse import unquote, urlparse

import httpx
import pymupdf

from ..config import settings
from .extract import USER_AGENT, extract_web
from .manifest import Entry, default_title, is_url, read_manifest, write_manifest

MIN_WORDS = 200   # sub atât, probabil textul e încărcat prin JavaScript și extractorul nu-l vede


def _pdf_filename(r: httpx.Response, url: str) -> str:
    """Numele fișierului: din antetul Content-Disposition, altfel din URL."""
    m = re.search(r"filename\*?=(?:UTF-8'')?\"?([^\";]+)", r.headers.get("content-disposition", ""))
    name = unquote(m.group(1)) if m else Path(unquote(urlparse(url).path)).name
    name = re.sub(r"[^\w.\- ]+", "_", name).strip() or "document"
    return name if name.lower().endswith(".pdf") else name + ".pdf"


def fetch_pdf(url: str) -> tuple[bytes, str] | None:
    """(conținutul, numele fișierului) dacă linkul e un PDF; None dacă e altceva (pagină HTML)."""
    with httpx.stream("GET", url, headers={"User-Agent": USER_AGENT}, follow_redirects=True, timeout=60) as r:
        if r.status_code != 200:
            raise RuntimeError(f"HTTP {r.status_code}")
        is_pdf = "pdf" in r.headers.get("content-type", "").lower() or urlparse(url).path.lower().endswith(".pdf")
        if not is_pdf:
            return None
        data = r.read()
    if not data.startswith(b"%PDF"):
        raise RuntimeError("serverul nu a trimis un PDF valid (poate cere autentificare?)")
    return data, _pdf_filename(r, url)


def download_pdf(url: str, category: str, data_dir: Path, known_uris: set[str]) -> Entry | None:
    """Descarcă PDF-ul, dacă linkul chiar e un PDF. None dacă e altceva (pagină HTML)."""
    got = fetch_pdf(url)
    if got is None:
        return None
    data, name = got

    folder = data_dir / "raw" / "pdfs" / category
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    uri = path.relative_to(data_dir / "raw").as_posix()
    if uri in known_uris:
        raise RuntimeError(f"există deja un document la {uri}")
    path.write_bytes(data)
    with pymupdf.open(path) as doc:
        meta_title = ((doc.metadata or {}).get("title") or "").strip()
        pages = doc.page_count
    print(f"      PDF descărcat: {uri} ({pages} pagini, {len(data) // 1024} KB)")
    return Entry("pdf", uri, source_url=url, title=meta_title if len(meta_title) > 3 else path.stem,
                 category=category)


def fetch_url(url: str, category: str | None, data_dir: Path, known_uris: set[str], vendor: str | None = None,
              doc_type: str | None = None, language: str | None = None) -> tuple[Entry, str | None]:
    """Un URL -> intrare de manifest (PDF descărcat sau pagină web verificată). Nu scrie manifestul.

    Întoarce (intrarea, avertisment sau None). Ridică excepție dacă linkul nu poate fi folosit.
    Folosit și de API (încărcarea din interfață), nu doar de linia de comandă.
    """
    # 1. e un PDF? îl descărcăm (categoria decide folderul)
    pdf = download_pdf(url, category or "necategorizat", data_dir, known_uris)
    if pdf:
        pdf.vendor, pdf.doc_type, pdf.language = vendor, doc_type, language
        return pdf, None
    # 2. altfel e o pagină web
    ex = extract_web(url, data_dir)        # salvează și copia paginii în data/raw/web/
    words = sum(len(t.split()) for _, t in ex.pages)
    if words == 0:
        raise RuntimeError("pagina nu are text extractibil (probabil e încărcat prin JavaScript)")
    entry = Entry("web", url, source_url=url, title=ex.title or default_title(url), vendor=vendor,
                  category=category, doc_type=doc_type or "articol", language=language)
    warn = f"doar {words} cuvinte extrase; verifică cu preview" if words < MIN_WORDS else None
    return entry, warn


def main():
    p = argparse.ArgumentParser(description="Adaugă pagini web în manifest")
    p.add_argument("urls", nargs="*")
    p.add_argument("--from-file", help="fișier text cu câte un URL pe rând (cale din container, ex: /data/linkuri.txt)")
    p.add_argument("--category", help="categoria (eticheta clasificatorului), ex: camere, nvr, general")
    p.add_argument("--doc-type", help="fisa_tehnica, manual_utilizare, manual_instalare, articol, ...")
    p.add_argument("--language", help="ro / en")
    p.add_argument("--vendor")
    args = p.parse_args()

    urls = list(args.urls)
    if args.from_file:
        lines = Path(args.from_file).read_text(encoding="utf-8-sig").splitlines()
        urls += [l.strip() for l in lines if l.strip() and not l.strip().startswith("#")]
    if not urls:
        p.error("dă cel puțin un URL sau --from-file")

    data_dir = Path(settings.data_dir)
    path = data_dir / "manifest.csv"
    entries = read_manifest(path)
    known = {e.uri for e in entries}
    known_sources = {e.source_url for e in entries if e.source_url}

    for url in urls:
        if not is_url(url):
            print(f"  ! {url}: nu e un URL (trebuie să înceapă cu http:// sau https://)")
            continue
        if url in known or url in known_sources:
            print(f"  = {url}: există deja în manifest")
            continue
        try:
            entry, warn = fetch_url(url, args.category, data_dir, known, args.vendor, args.doc_type, args.language)
        except Exception as e:
            print(f"  ! {url}: {e}")
            continue
        entries.append(entry)
        known.add(entry.uri)
        known_sources.add(url)
        write_manifest(path, entries)   # salvăm după fiecare document: o eroare ulterioară nu pierde nimic
        print(f"  + {url}\n      titlu: {entry.title} | categorie: {entry.category or '-'}"
              + (f"\n      ATENȚIE: {warn}" if warn else ""))

    write_manifest(path, entries)
    print(f"Manifestul are acum {len(entries)} rânduri.")


if __name__ == "__main__":
    main()

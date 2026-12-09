"""Previzualizarea extragerii: textul unui document înainte și după curățare, plus chunk-urile rezultate.

Nu scrie nimic în baza de date și nu calculează embeddings, deci e rapidă: o folosești ca să
verifici un document nou înainte de ingestie (tabelele s-au extras bine? curățarea a scos prea mult?).

Rulare:
    docker compose exec backend python -m app.ingestion.preview pdfs/camere/fisa.pdf
    docker compose exec backend python -m app.ingestion.preview https://exemplu.ro/articol
    docker compose exec backend python -m app.ingestion.preview --all          # toate din manifest
    docker compose exec backend python -m app.ingestion.preview fisa.pdf --max-words 150

Rezultat, în data/extracted/<nume-document>/:
    1_brut.md      textul exact cum l-a extras pymupdf4llm / trafilatura
    2_curatat.md   după curățare (antete/subsoluri, numere de pagină, cratime, diacritice)
    3_bucati.md    chunk-urile, cu secțiunea, paginile și numărul de cuvinte
Sfat: deschide-le în VS Code cu Ctrl+Shift+V (previzualizare Markdown: tabelele apar formatate).
"""
import argparse
import re
from pathlib import Path
from urllib.parse import unquote, urlparse

from ..config import settings
from .chunking import make_chunks, make_context
from . import boilerplate
from .clean import clean_pages
from .extract import extract_cached
from .manifest import default_title, entry_from_uri, read_manifest
from .quality import detect_language


def slugify(uri: str) -> str:
    """Nume de folder din calea fișierului sau din URL."""
    if uri.startswith(("http://", "https://")):
        p = urlparse(uri)
        name = f"{p.netloc}_{Path(unquote(p.path)).name or 'index'}"
    else:
        name = Path(uri).stem
    return re.sub(r"[^\w.-]+", "_", name)[:80]


def pages_to_md(pages: list[tuple[int | None, str]]) -> str:
    """Paginile într-un singur fișier, cu un marcaj vizibil la începutul fiecărei pagini."""
    return "\n\n".join(f"<!-- ========== pagina {n} ========== -->\n\n{t}" if n else t
                       for n, t in pages)


def n_words(pages: list[tuple[int | None, str]]) -> int:
    return sum(len(t.split()) for _, t in pages)


def n_lines(pages: list[tuple[int | None, str]]) -> int:
    return sum(len([l for l in t.splitlines() if l.strip()]) for _, t in pages)


def preview(source_type: str, uri: str, title: str | None, max_words: int, overlap: int,
            engine: str, vendor: str | None = None) -> str:
    ex = extract_cached(source_type, uri, Path(settings.data_dir), engine)
    # la fel ca la ingestie: curățare + paragrafele repetate (lista din data/boilerplate.json)
    clean, _ = boilerplate.strip(clean_pages(ex.pages), uri,
                                 boilerplate.load(Path(settings.data_dir) / "boilerplate.json"))
    chunks = make_chunks(clean, max_words=max_words, overlap_words=overlap)
    title = title or ex.title or default_title(uri)

    # alt motor decât cel configurat -> folder separat, ca să poți compara rezultatele
    suffix = "" if engine == settings.pdf_engine or source_type == "web" else f"__{engine}"
    out = Path(settings.data_dir) / "extracted" / (slugify(uri) + suffix)
    out.mkdir(parents=True, exist_ok=True)
    (out / "1_brut.md").write_text(pages_to_md(ex.pages), encoding="utf-8")
    (out / "2_curatat.md").write_text(pages_to_md(clean), encoding="utf-8")

    sizes = [c.n_words for c in chunks]
    lines = [
        f"# Bucăți: {title}",
        "",
        f"- Sursă: `{uri}`",
        f"- {len(chunks)} chunks · max_words={max_words} · overlap={overlap}",
        f"- Cuvinte pe bucată: min {min(sizes, default=0)} · medie {sum(sizes) // max(len(sizes), 1)} · max {max(sizes, default=0)}",
        "",
    ]
    for i, c in enumerate(chunks):
        pages = "" if c.page_start is None else (
            f" · p. {c.page_start}" if c.page_start == c.page_end else f" · p. {c.page_start}–{c.page_end}")
        lines += ["---", "", f"## Bucata {i}{pages} · {c.n_words} cuvinte", "",
                  f"> **Context:** {make_context(title, c.section, vendor)}", "", c.text, ""]
    (out / "3_bucati.md").write_text("\n".join(lines), encoding="utf-8")

    removed = n_lines(ex.pages) - n_lines(clean)
    warn = ""
    if n_words(clean) < 200:
        warn = ("\n    ATENȚIE: foarte puțin text. Pagină încărcată prin JavaScript?" if source_type == "web"
                else "\n    ATENȚIE: foarte puțin text. PDF scanat (imagini)? Ar avea nevoie de OCR.")
    q = ex.quality
    qline = "" if not q else (
        f"\n    calitate: {q['coverage']:.0%} din cuvintele PDF-ului"
        + (f" · pagini cu pierderi: {q['low_pages']}" if q["low_pages"] else "")
        + (f" · pagini fără text (scanate?): {q['empty_pages']}" if q["empty_pages"] else ""))
    lang = detect_language("\n".join(t for _, t in clean)) or "?"
    return (f"{n_words(ex.pages)} cuvinte brut -> {n_words(clean)} după curățare "
            f"({removed} rânduri eliminate) -> {len(chunks)} chunks · limba detectată: {lang}{qline}"
            f"\n    salvat în data/extracted/{out.name}/{warn}")


def main():
    p = argparse.ArgumentParser(description="Previzualizare extragere (fără bază de date)")
    p.add_argument("targets", nargs="*", help="cale PDF relativă la data/raw/ sau URL")
    p.add_argument("--all", action="store_true", help="toate documentele din manifest")
    p.add_argument("--max-words", type=int, default=250)
    p.add_argument("--overlap", type=int, default=50)
    p.add_argument("--engine", choices=["classic", "columns", "lines", "layout"], default=settings.pdf_engine,
                   help="motorul de extragere PDF (implicit: cel din setări)")
    args = p.parse_args()

    manifest = {e.uri: e for e in read_manifest(Path(settings.data_dir) / "manifest.csv")}
    items = []
    for t in (list(manifest) if args.all else args.targets):
        e = manifest.get(t) or entry_from_uri(t)   # din manifest, dacă există (pentru titlu)
        items.append((e.source_type, t, e.title, e.vendor))
    if not items:
        p.error("dă o cale/URL sau folosește --all")

    for source_type, uri, title, vendor in items:
        try:
            print(f"{uri}\n    {preview(source_type, uri, title, args.max_words, args.overlap, args.engine, vendor)}")
        except Exception as ex:
            print(f"{uri}\n    EROARE: {type(ex).__name__}: {ex}")


if __name__ == "__main__":
    main()

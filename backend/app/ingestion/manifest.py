"""Lista de documente (data/manifest.csv): "dataset-ul" proiectului.

Un rând per document, cu linkul public și etichetele lui. Fișierul se poate deschide direct
în Excel: folosim separatorul ';' și BOM UTF-8 (setările regionale românești + diacritice).
La citire acceptăm și ',' (dacă fișierul a fost salvat altfel).
"""
import csv
import io
from dataclasses import astuple, dataclass
from pathlib import Path
from urllib.parse import unquote, urlparse

COLUMNS = ["source_type", "uri", "source_url", "title", "vendor", "category", "doc_type", "language"]


@dataclass
class Entry:
    source_type: str          # 'pdf' sau 'web'
    uri: str                  # PDF: cale relativă la data/raw/ ; web: URL
    source_url: str | None = None
    title: str | None = None
    vendor: str | None = None
    category: str | None = None
    doc_type: str | None = None
    language: str | None = None


def is_url(uri: str) -> bool:
    return uri.startswith(("http://", "https://"))


def default_title(uri: str) -> str:
    """Titlu de rezervă, din numele fișierului sau din URL ("HOTARARE nr 301", nu "HOTARARE%20nr%20301")."""
    p = urlparse(uri)
    name = Path(unquote(p.path)).stem if p.path.strip("/") else p.netloc
    return name or uri


def entry_from_uri(uri: str) -> Entry:
    """Intrare minimă pentru un document care nu e (încă) în manifest.

    Categoria se deduce din folder: pdfs/camere/fisa.pdf -> 'camere'.
    """
    if is_url(uri):
        return Entry("web", uri)
    parts = Path(uri).parts
    category = parts[1] if len(parts) >= 3 and parts[0] == "pdfs" else None
    return Entry("pdf", uri, category=category)


def read_manifest(path: Path) -> list[Entry]:
    if not path.exists():
        return []
    text = path.read_text(encoding="utf-8-sig")             # utf-8-sig: ignoră BOM-ul pus de Excel
    lines = text.splitlines()
    if not lines:
        return []
    delimiter = ";" if lines[0].count(";") > lines[0].count(",") else ","
    entries = []
    for i, row in enumerate(csv.DictReader(lines, delimiter=delimiter), start=2):
        row = {k.strip(): (v or "").strip() for k, v in row.items() if k}
        if not row.get("uri"):
            continue                                         # rând gol
        if row.get("source_type") not in ("pdf", "web"):
            raise ValueError(f"manifest.csv, rândul {i}: source_type trebuie să fie 'pdf' sau 'web'")
        entries.append(Entry(**{c: (row.get(c) or None) for c in COLUMNS}))
    return entries


def write_manifest(path: Path, entries: list[Entry]) -> None:
    buf = io.StringIO()
    w = csv.writer(buf, delimiter=";", lineterminator="\n")
    w.writerow(COLUMNS)
    for e in entries:
        w.writerow(["" if v is None else v for v in astuple(e)])
    path.write_text(buf.getvalue(), encoding="utf-8-sig")

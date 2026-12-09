"""Paragrafele repetate de la o fișă la alta: textul legal și descrierile de tehnologii.

Fișele Dahua repetă aceleași paragrafe de marketing: „Launched by Dahua Technology, WizSense is…”
apare în 71 de fișe, „SMD Plus…” în 61. Măsurat pe cele 212 fișe, copiile în plus ale
descrierilor de tehnologii erau 18% din tot textul. Ele încurcă de două ori:
  - la căutare, zeci de chunks aproape identice concurează cu tabelul care are răspunsul;
  - la clasificator, același text ajunge și în training, și în test (scor umflat).

Ce facem:
  - text legal („© 2024 Dahua. All rights reserved…”): se scoate peste tot. E recunoscut după
    conținut, deci funcționează și pentru un document nou, înainte de orice listă.
  - descriere de tehnologie (proză de cel puțin MIN_WORDS cuvinte și două propoziții, prezentă
    identic în cel puțin MIN_DOCS documente): rămâne întreagă într-un singur document, primul din
    manifest care o conține (ca „ce este SMD Plus?” să aibă în continuare răspuns). În celelalte
    rămâne doar titlul ei („**SMD Plus**”): se vede în continuare că produsul are tehnologia.
  - rândurile scurte și listele („- 12 VDC/PoE power supply…”) rămân: sunt caracteristici ale
    produsului, chiar dacă le au mai multe modele.

Lista se calculează pe tot corpusul (build) și se salvează în data/boilerplate.json. Ingestia
completă (python -m app.ingestion) o recalculează la fiecare rulare; un document încărcat
singur (pagina Date) folosește lista existentă.
"""
import json
import re
from collections.abc import Iterable, Iterator
from pathlib import Path

MIN_WORDS = 20
MIN_DOCS = 3
LEGAL = re.compile(r"all rights reserved", re.IGNORECASE)

Pages = list[tuple[int | None, str]]


def _key(text: str) -> str:
    """Forma de comparat: fără marcaje Markdown și buline, spații simple, litere mici."""
    return re.sub(r"\s+", " ", re.sub(r"[*#_·•]|^\s*-\s", " ", text, flags=re.MULTILINE)).strip().lower()


def _words(text: str) -> int:
    return len(re.findall(r"\w+", text))


def _paragraphs(text: str) -> Iterator[tuple[int, int, list[str]]]:
    """(început, sfârșit, rânduri) pentru fiecare paragraf din afara tabelelor; liniile sunt
    numerotate în text.splitlines(), paragrafele sunt separate de rânduri goale sau de tabele."""
    lines = text.splitlines()
    start = None
    for i, line in enumerate(lines + [""]):
        breaks = not line.strip() or line.lstrip().startswith("|")
        if breaks and start is not None:
            yield start, i, lines[start:i]
            start = None
        elif not breaks and start is None:
            start = i


def _is_description(lines: list[str]) -> bool:
    """Descriere = proză cu cel puțin două propoziții. Nu sunt descrieri: listele („- Built-in
    Multi-core Light, the max. IR distance is 30 m…”, caracteristici ale produsului), titlurile
    Markdown (antetul fișei) și enumerările („No SD card; SD card full; …”)."""
    if any(l.lstrip().startswith(("- ", "#")) for l in lines):
        return False
    return len(re.findall(r"[.!?](\s|$)", " ".join(lines))) >= 2


def _title(lines: list[str]) -> str | None:
    """Titlul paragrafului: primul rând, dacă e îngroșat / titlu Markdown sau scurt și fără punct."""
    first = lines[0].strip()
    if len(lines) > 1 and (first.startswith(("**", "#")) or
                           (_words(first) <= 6 and not first.endswith((".", ",", ";", ":")))):
        return first
    return None


def build(docs: Iterable[tuple[str, Pages]]) -> dict:
    """docs = (uri, paginile curățate), în ordinea din manifest -> lista paragrafelor repetate."""
    found: dict[str, dict] = {}
    for uri, pages in docs:
        seen = set()
        for _, text in pages:
            for _, _, lines in _paragraphs(text):
                p = "\n".join(lines)
                if _words(p) < MIN_WORDS or not _is_description(lines) or LEGAL.search(p):
                    continue
                k = _key(p)
                if k in seen:
                    continue
                seen.add(k)
                item = found.setdefault(k, {"title": _title(lines), "kept_in": uri, "docs": 0,
                                            "words": _words(p), "example": p[:120]})
                item["docs"] += 1
    paragraphs = {k: v for k, v in found.items() if v["docs"] >= MIN_DOCS}
    return {"min_words": MIN_WORDS, "min_docs": MIN_DOCS, "paragraphs": paragraphs}


def save(table: dict, path: Path):
    path.write_text(json.dumps(table, ensure_ascii=False, indent=1), encoding="utf-8")


def load(path: Path) -> dict:
    if not path.exists():
        return {"paragraphs": {}}
    return json.loads(path.read_text(encoding="utf-8"))


def strip(pages: Pages, uri: str, table: dict) -> tuple[Pages, dict]:
    """Aplică lista unui document: scoate textul legal, reduce descrierile repetate la titlu.
    Întoarce paginile și câte paragrafe/cuvinte au fost scoase (pentru raportare)."""
    known = table.get("paragraphs", {})
    stats = {"legal": 0, "descrieri": 0, "cuvinte": 0}
    kept_here: set[str] = set()
    out: Pages = []
    for n, text in pages:
        lines = text.splitlines()
        replace: list[tuple[int, int, list[str]]] = []
        for a, b, para in _paragraphs(text):
            p = "\n".join(para)
            if LEGAL.search(p):
                replace.append((a, b, []))
                stats["legal"] += 1
                stats["cuvinte"] += _words(p)
                continue
            k = _key(p)
            item = known.get(k)
            if not item:
                continue
            if item["kept_in"] == uri and k not in kept_here:
                kept_here.add(k)                      # documentul care păstrează descrierea întreagă
                continue
            title = item.get("title")
            replace.append((a, b, [title] if title else []))
            stats["descrieri"] += 1
            stats["cuvinte"] += _words(p) - (_words(title) if title else 0)
        for a, b, new in reversed(replace):
            lines[a:b] = new
        out.append((n, re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()))
    return out, stats

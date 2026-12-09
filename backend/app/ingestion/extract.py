"""Extragerea textului din PDF-uri și pagini web.

Rezultatul e mereu o listă de pagini: (numărul paginii, text în format Markdown).
Markdown păstrează titlurile de secțiuni (# ...) și tabelele (| ... |), importante
pentru fișele tehnice, unde specificațiile sunt aproape mereu în tabele.
"""
import hashlib
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from urllib.parse import urlparse

import httpx
import pymupdf
import pymupdf4llm
import trafilatura
from trafilatura.utils import decode_file

from .quality import summarize

USER_AGENT = "Mozilla/5.0 (compatible; LocalRAG-course-project/0.1)"


@dataclass
class Extracted:
    pages: list[tuple[int | None, str]]   # (pagina, text); paginile web au pagina None
    title: str | None
    n_pages: int | None
    quality: dict | None = None           # doar PDF: acoperirea extragerii (vezi quality.summarize)


def find_columns(page: pymupdf.Page) -> list[pymupdf.Rect] | None:
    """Zonele de citit, în ordine, pentru o pagină pe două coloane; None = pagina nu are două coloane.

    Căutăm o verticală („culoarul” dintre coloane) în treimea din mijloc a paginii pe care
    n-o taie niciun bloc de text din corpul paginii. Blocurile de sus (titlul) și de jos
    (subsolul) au voie să treacă peste ea: ele devin o zonă separată, pe toată lățimea.
    Rezultat: [sus (dacă există), coloana stângă, coloana dreaptă, jos (dacă există)].
    """
    W, H = page.rect.width, page.rect.height
    blocks = [pymupdf.Rect(b[:4]) for b in page.get_text("blocks") if b[6] == 0 and b[4].strip()]
    if len(blocks) < 4:
        return None
    # antetul paginii (modelul + o bară decorativă la fișele Dahua) rămâne zonă separată: marginile
    # barei, prelungite prin coloana de sub ea, erau luate drept separatoare de coloană în tabel
    header = max((b.y1 for b in blocks if b.y1 <= H * 0.08), default=0)
    blocks = [b for b in blocks if b.y1 > header]
    candidates = []                                   # (x, y_sus, y_jos) pentru fiecare verticală validă
    for x in range(int(W * 0.35), int(W * 0.65), 2):
        crossing = [b for b in blocks if b.x0 < x - 1 and b.x1 > x + 1]
        top = [b for b in crossing if b.y1 <= H * 0.35]          # titluri, pe toată lățimea
        bottom = [b for b in crossing if b.y0 >= H * 0.85]       # subsol
        if len(top) + len(bottom) < len(crossing):              # un bloc din corp taie verticala
            continue
        y_top = max((b.y1 for b in top), default=0)
        y_top = max(y_top, header + 2) if header else y_top
        y_bot = min((b.y0 for b in bottom), default=H)
        candidates.append((x, y_top, y_bot))
    if not candidates:
        return None
    # culoarul = cel mai lung șir de verticale valide alăturate; tăiem pe mijlocul lui
    runs, run = [], [candidates[0]]
    for c in candidates[1:]:
        if c[0] - run[-1][0] <= 2:
            run.append(c)
        else:
            runs.append(run)
            run = [c]
    runs.append(run)
    best = max(runs, key=len)
    x, y_top, y_bot = best[len(best) // 2]
    body = [b for b in blocks if b.y0 >= y_top and b.y1 <= y_bot]
    left = sum(b.get_area() for b in body if b.x1 <= x)
    right = sum(b.get_area() for b in body if b.x0 >= x)
    if min(left, right) < 0.15 * (left + right):      # o „coloană” aproape goală: nu e pe două coloane
        return None
    zones = []
    if y_top > 0:
        zones.append(pymupdf.Rect(0, 0, W, y_top))
    zones += [pymupdf.Rect(0, y_top, x, y_bot), pymupdf.Rect(x, y_top, W, y_bot)]
    if y_bot < H:
        zones.append(pymupdf.Rect(0, y_bot, W, H))
    return zones


def _crop_zone(doc: pymupdf.Document, pno: int, zone: pymupdf.Rect) -> pymupdf.Document:
    """Copie a paginii în care rămâne DOAR conținutul zonei.

    Nu e suficient să ascunzi restul (cropbox / show_pdf_page): detectorul de tabele vede în
    continuare liniile din afara zonei. Așa că le ștergem efectiv (redactare): textul, imaginile
    și desenele aflate complet în afara zonei.
    """
    tmp = pymupdf.open()
    tmp.insert_pdf(doc, from_page=pno, to_page=pno)
    page = tmp[0]
    R, z = page.rect, zone + (-0.5, -0.5, 0.5, 0.5)       # 0,5 pt marjă: nu atingem textul de la margine
    for r in (pymupdf.Rect(R.x0, R.y0, R.x1, z.y0), pymupdf.Rect(R.x0, z.y1, R.x1, R.y1),
              pymupdf.Rect(R.x0, z.y0, z.x0, z.y1), pymupdf.Rect(z.x1, z.y0, R.x1, z.y1)):
        if r.width > 0.5 and r.height > 0.5:
            page.add_redact_annot(r)
    page.apply_redactions(images=pymupdf.PDF_REDACT_IMAGE_REMOVE,
                          graphics=pymupdf.PDF_REDACT_LINE_ART_REMOVE_IF_COVERED,
                          text=pymupdf.PDF_REDACT_TEXT_REMOVE)
    page.set_cropbox(zone & R)
    return tmp


def split_columns(doc: pymupdf.Document) -> tuple[pymupdf.Document, list[int]]:
    """PDF nou, pe o singură coloană: fiecare pagină pe două coloane devine mai multe pagini
    (sus, stânga, dreapta, jos), în ordinea de citire. Întoarce și pagina originală a fiecăreia."""
    out, page_of = pymupdf.open(), []
    for i, page in enumerate(doc):
        zones = find_columns(page)
        for z in zones or [None]:
            if z is None:
                out.insert_pdf(doc, from_page=i, to_page=i)
            else:
                out.insert_pdf(_crop_zone(doc, i, z))
            page_of.append(i + 1)
    return out, page_of


LIGATURES = str.maketrans({"\ufb00": "ff", "\ufb01": "fi", "\ufb02": "fl", "\ufb03": "ffi", "\ufb04": "ffl"})


def _norm(text: str) -> str:
    """Text comparabil între PDF și Markdown: fără marcaje Markdown/HTML, litere mici, spații simple."""
    text = text.translate(LIGATURES)
    text = re.sub(r"<br\s*/?>|</?u>|</?mark>|[|*_#`]", " ", text)
    return re.sub(r"\s+", " ", text).strip().lower()


def coverage(page: pymupdf.Page, md: str) -> float:
    """Ce parte din cuvintele paginii (textul simplu, complet) se regăsesc în Markdown."""
    from collections import Counter
    words = Counter(re.findall(r"\w+", _norm(page.get_text())))
    found = Counter(re.findall(r"\w+", _norm(md)))
    total = sum(words.values())
    return 1.0 if total == 0 else sum(min(c, found[w]) for w, c in words.items()) / total


def recover_missing_lines(page: pymupdf.Page, md: str) -> str:
    """Adaugă rândurile de text pe care extragerea le-a pierdut (ex. un titlu pe o bară gri,
    „înghițit” de un tabel), la locul lor în ordinea de citire.

    Parcurgem rândurile paginii de sus în jos. Un rând prezent în Markdown ne dă poziția;
    rândurile lipsă se inserează înaintea următorului rând găsit (titlurile îngroșate, cu **).
    """
    # comparăm doar literele și cifrele: „2688 × 1520” din PDF = „2688× 1520” din tabel
    compact = lambda s: re.sub(r"\W+", "", _norm(s))
    md_lines = md.splitlines()
    md_norm = [compact(l) for l in md_lines]
    full = "".join(md_norm)
    src = []
    for b in page.get_text("dict")["blocks"]:
        for line in b.get("lines", []):
            text = "".join(s["text"] for s in line["spans"]).strip()
            if text:
                bold = all("bold" in s["font"].lower() or s["flags"] & 16 for s in line["spans"] if s["text"].strip())
                src.append((line["bbox"][1], line["bbox"][0], text, bold))
    src.sort()
    inserts: dict[int, list[str]] = {}
    missing: list[str] = []
    cursor = 0
    for _, _, text, bold in src:
        n = compact(text)
        if not n:
            continue
        if n in full:
            # poziția: primul rând de la cursor încolo care conține textul
            for k in range(cursor, len(md_norm)):
                if n in md_norm[k]:
                    cursor = k
                    break
            if missing:
                at = cursor
                # nu rupem un tabel: dacă poziția e în interiorul lui, inserăm după el
                while 0 < at < len(md_lines) and md_lines[at - 1].lstrip().startswith("|") \
                        and md_lines[at].lstrip().startswith("|"):
                    at += 1
                inserts.setdefault(at, []).extend(missing)
                missing = []
        else:
            missing.append(f"**{text}**" if bold else text)
    out = []
    for k, line in enumerate(md_lines):
        if k in inserts:
            out += inserts[k] + [""]
        out.append(line)
    tail = inserts.get(len(md_lines), []) + missing
    if tail:
        out += [""] + tail
    return "\n".join(out)


def _columns_markdown(src: pymupdf.Document) -> list[str]:
    """Markdown pentru fiecare pagină (zonă) a PDF-ului pe o coloană, cu strategia aleasă pe zonă:
    "lines_strict" (tabele curate) dacă păstrează practic tot textul, altfel "lines" (găsește și
    tabelele fără linii orizontale; rândurile rupte se lipesc în curățare). Apoi recuperăm rândurile lipsă."""
    out = []
    for k, page in enumerate(src):
        best, best_cov = "", -1.0
        for strategy in ("lines_strict", "lines"):
            md = pymupdf4llm.to_markdown(src, pages=[k], show_progress=False, table_strategy=strategy)
            cov = coverage(page, md)
            if cov > best_cov + 0.01:            # "lines" doar dacă aduce clar mai mult text
                best, best_cov = md, cov
            if cov >= 0.97:
                break
        out.append(recover_missing_lines(page, best))
    return out


def extract_pdf(path: Path, engine: str = "classic") -> Extracted:
    """engine:
    - "classic": detectează tabelele după linii/fundaluri (table_strategy="lines_strict").
      Pe fișele tehnice cu două coloane separă corect tabelele de specificații.
    - "columns": paginile pe două coloane sunt tăiate întâi în coloane și citite pe rând (vezi
      find_columns), ca titlurile de secțiune să rămână lângă tabelele lor. Pe fiecare zonă,
      strategia de tabel se alege după acoperire (_columns_markdown), iar rândurile pierdute
      se recuperează (recover_missing_lines).
    - "lines": ca "classic", dar table_strategy="lines", mai tolerant la tabelele cărora le
      lipsesc unele linii (pe fișa IPC-HDBW2449E-S-IL, "lines_strict" a sărit tabelul "Alarm").
    - "layout": motorul nou din pymupdf4llm 2.x (rețea neuronală pentru structura paginii,
      cu OCR). Pe fișele Dahua testate a amestecat coloanele în același tabel și a pierdut
      punctele zecimale ("63.6 m" -> "636 m").
    """
    pymupdf4llm.use_layout(engine == "layout")
    strategy = {"classic": "lines_strict", "lines": "lines"}
    kwargs = {} if engine == "layout" else {"table_strategy": strategy.get(engine, "lines_strict")}
    with pymupdf.open(path) as doc:
        title = (doc.metadata or {}).get("title") or None
        n_pages = doc.page_count
        if engine == "columns":
            src, page_of = split_columns(doc)
            texts = _columns_markdown(src)
        else:
            page_of = list(range(1, n_pages + 1))
            chunks = pymupdf4llm.to_markdown(doc, page_chunks=True, show_progress=False, **kwargs)
            texts = [ch.get("text", "") for ch in chunks]
        # zonele aceleiași pagini originale se unesc la loc (pagina rămâne cunoscută pentru citare)
        pages: list[tuple[int | None, str]] = []
        for i, text in enumerate(texts):
            page_no = page_of[i] if i < len(page_of) else i + 1
            if pages and pages[-1][0] == page_no:
                pages[-1] = (page_no, pages[-1][1] + "\n\n" + text)
            else:
                pages.append((page_no, text))
        # calitatea: ce parte din cuvintele fiecărei pagini a ajuns în textul extras
        scores = []
        for page_no, text in pages:
            page = doc[page_no - 1]
            scores.append((page_no, coverage(page, text), len(re.findall(r"\w+", page.get_text()))))
    return Extracted(pages=pages, title=title, n_pages=n_pages, quality=summarize(scores))


def extract(source_type: str, uri: str, data_dir: Path, engine: str = "classic") -> Extracted:
    """Punctul comun de intrare: PDF (cale relativă la data/raw/) sau pagină web (URL)."""
    if source_type == "pdf":
        path = data_dir / "raw" / uri
        if not path.exists():
            raise FileNotFoundError(f"fișierul {path} nu există")
        return extract_pdf(path, engine)
    return extract_web(uri, data_dir)


# Crește numărul când se schimbă codul de extragere: rezultatele vechi din cache nu mai sunt valabile.
EXTRACT_VERSION = 1


def extract_cached(source_type: str, uri: str, data_dir: Path, engine: str = "classic") -> Extracted:
    """Ca extract(), dar rezultatul unui PDF se păstrează în data/cache/extract/.

    Extragerea „columns” durează câteva secunde pe fișă, iar ingestia completă citește fiecare
    document de două ori (o dată pentru lista paragrafelor repetate, o dată pentru încărcare).
    Cheia e conținutul fișierului + motorul + EXTRACT_VERSION + versiunile bibliotecilor: un PDF
    înlocuit, un cod de extragere schimbat sau un upgrade de pymupdf4llm duc la o extragere nouă.
    Paginile web se citesc din copia salvată în data/raw/web/ (vezi fetch_html)."""
    if source_type != "pdf":
        return extract(source_type, uri, data_dir, engine)
    path = data_dir / "raw" / uri
    if not path.exists():
        raise FileNotFoundError(f"fișierul {path} nu există")
    return extract_pdf_cached(path, data_dir, engine, uri)


def extract_pdf_cached(path: Path, data_dir: Path, engine: str = "classic", uri: str = "") -> Extracted:
    """Partea de PDF din extract_cached, pentru orice cale (și un fișier temporar: propunerea de categorie
    extrage PDF-ul înainte de încărcare, iar încărcarea care urmează îl găsește apoi în cache)."""
    versions = f"|{engine}|v{EXTRACT_VERSION}|pymupdf{pymupdf.VersionBind}|4llm{pymupdf4llm.__version__}"
    key = hashlib.sha256(path.read_bytes() + versions.encode()).hexdigest()
    cache = data_dir / "cache" / "extract" / f"{key}.json"
    if cache.exists():
        d = json.loads(cache.read_text(encoding="utf-8"))
        return Extracted(pages=[(n, t) for n, t in d["pages"]], title=d["title"],
                         n_pages=d["n_pages"], quality=d["quality"])
    ex = extract_pdf(path, engine)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps({"uri": uri, "engine": engine, **asdict(ex)}, ensure_ascii=False),
                     encoding="utf-8")
    return ex


def _decode_html(r: httpx.Response) -> str:
    """Textul paginii, cu codificarea corectă.

    Unele site-uri (ex. e-guvernare.ro) declară codificarea doar în <meta charset=...>,
    nu și în răspunsul serverului; httpx ar presupune UTF-8 și ar strica â, î ("�n").
    """
    if "charset=" in r.headers.get("content-type", "").lower():
        return r.text
    m = re.search(rb"<meta[^>]+charset=[\"']?([\w-]+)", r.content[:5000], re.IGNORECASE)
    if m:
        try:
            return r.content.decode(m.group(1).decode(), errors="replace")
        except LookupError:
            pass
    return decode_file(r.content)        # detectare automată (trafilatura)


# Etichete "inline" după care punem un spațiu: altfel <span>ABF</span><span>Auto Back Focus</span>
# devine "ABFAuto Back Focus" și căutarea după cuvântul "ABF" nu mai găsește nimic.
INLINE_CLOSE = re.compile(r"(</(?:span|strong|b|em|i|a|dt|th|td|label|small)>)", re.IGNORECASE)


def web_snapshot_path(url: str, data_dir: Path) -> Path:
    """Unde se păstrează copia unei pagini web: data/raw/web/www.kmw.ro_tehnic_dictionar-termeni_1a2b3c4d.html
    (adresa, citibilă, + 8 caractere din hash-ul URL-ului întreg, ca două adrese apropiate să nu se suprapună)."""
    p = urlparse(url)
    slug = re.sub(r"[^\w.-]+", "_", p.netloc + p.path).strip("_")[:100]
    return data_dir / "raw" / "web" / f"{slug}_{hashlib.sha1(url.encode()).hexdigest()[:8]}.html"


def fetch_html(url: str, data_dir: Path | None = None, refresh: bool = False) -> str:
    """HTML-ul paginii. Cu data_dir, prima descărcare se salvează în data/raw/web/, iar ingestiile următoare
    citesc copia: rezultatele nu se schimbă când se schimbă site-ul (ca la PDF-uri, documentul e cel
    descărcat atunci). refresh=True descarcă din nou și înlocuiește copia."""
    path = web_snapshot_path(url, data_dir) if data_dir else None
    if path and path.exists() and not refresh:
        return path.read_text(encoding="utf-8")
    # Descărcăm noi pagina: multe site-uri (ex. Wikipedia) refuză (403) cererile fără User-Agent clar
    r = httpx.get(url, headers={"User-Agent": USER_AGENT}, follow_redirects=True, timeout=30)
    if r.status_code != 200:
        raise RuntimeError(f"Pagina a răspuns HTTP {r.status_code}: {url}")
    html = _decode_html(r)
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(html, encoding="utf-8")
    return html


def extract_web(url: str, data_dir: Path | None = None, refresh: bool = False) -> Extracted:
    html = INLINE_CLOSE.sub(r"\1 ", fetch_html(url, data_dir, refresh))
    # trafilatura păstrează doar conținutul principal (fără meniuri, reclame, subsol)
    text = trafilatura.extract(html, output_format="markdown", include_tables=True,
                               include_links=False, include_images=False) or ""
    meta = trafilatura.extract_metadata(html)
    return Extracted(pages=[(None, text)], title=meta.title if meta else None, n_pages=None)

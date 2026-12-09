"""Împărțirea documentelor în chunks (chunks), ținând cont de structură.

Față de varianta din curs (fereastră fixă de N cuvinte), aici:
  1. tăiem doar între blocuri (paragrafe, tabele, liste), nu în mijlocul unei propoziții
     sau al unui tabel de specificații;
  2. reținem secțiunea (ultimul titlu # întâlnit) și paginile fiecărui chunk;
  3. lipim secțiunile foarte scurte de vecinele lor (o fișă tehnică are multe secțiuni
     de 2-3 rânduri, care singure n-ar avea destul context);
  4. overlap-ul = ultimele propoziții întregi din chunk-ul anterior (max overlap_words
     cuvinte), doar în aceeași secțiune; tabelele împărțite își repetă capul de tabel;
  5. mărimea se măsoară în cuvinte numărate cu \\w+ (vezi count_words), nu cu text.split():
     într-un tabel, "|Lens Mount|M16|" sunt 3 cuvinte, nu 2, iar un rând fără spații nu mai
     trece drept un singur cuvânt;
  6. fișele tehnice își împart tabelul de specificații în grupe, cu rânduri ca "|Lens||"
     (doar prima celulă completată). Tabelul se taie la fiecare grupă în sub-tabele, iar grupa
     devine secțiunea chunk-ului: contextul spune "Fișa · Port", nu doar "Fișa". Un tabel continuat
     pe pagina sau coloana următoare primește ca cap grupa din care face parte. Tot titluri
     (secțiuni) sunt și rândurile îngroșate singure ("**Accessories**") și rândurile scurte
     rămase text simplu când tabelul s-a pierdut la extragere ("Port");
  7. un glosar (listă "- Termen" + definiția pe rândurile următoare, ca dicționarul de termeni
     KMW) devine un chunk pe termen, cu termenul ca secțiune: "Dicționar de termeni · AGC Auto
     Gain Control". Altfel 3-4 definiții ar sta într-un chunk sub secțiunea "A", iar citarea și
     căutarea ar fi mai vagi. Regula nu schimbă niciun chunk din cele 202 fișe tehnice.
Comparația variantelor (fereastră fixă, v6, v7, un chunk pe grupă): notebooks/02_chunks.ipynb.
"""
import re
import unicodedata
from dataclasses import dataclass

# Crește numărul când schimbi regulile de împărțire: ingestia va reîncărca automat documentele.
CHUNKING_VERSION = 7
# (regula de glosar, punctul 7, a venit după v7 fără să crească numărul: nu schimbă niciun chunk din cele 202
# fișe, verificat chunk cu chunk față de baza de date, deci nu are rost să refacem embeddings pentru ele)

HEADING = re.compile(r"^#{1,6}\s+(.+)$")
LIST_ITEM = re.compile(r"^\s*([-*•·–]|\d+[.)])\s+")   # "- text", "• text", "1. text", "2) text"
WORD = re.compile(r"\w+")
BOLD_LINE = re.compile(r"^\*\*([^*]+)\*\*$")           # "**Dimensions (mm[inch])**"
MAX_SECTIONS = 5     # câte secțiuni (grupe) intră, cel mult, în eticheta unui chunk


def count_words(text: str) -> int:
    """Cuvintele unui text, ca secvențe de litere/cifre.

    text.split() taie doar la spații: un rând de tabel "|IPC|DH-IPC-H3DP-3F-0360B|V2.860.zip|"
    ar fi UN cuvânt, deși modelul de embeddings îl vede ca ~30 de tokeni. Cu \\w+ numărul de
    cuvinte urmărește mult mai bine numărul de tokeni (vezi notebooks/02_chunks.ipynb).
    """
    return len(WORD.findall(text))


@dataclass
class Block:
    page: int | None
    section: str | None
    text: str
    alone: bool = False       # termen de glosar: chunk separată, nelipită de vecini

    @property
    def words(self) -> int:
        return count_words(self.text)


@dataclass
class Chunk:
    text: str
    section: str | None
    page_start: int | None
    page_end: int | None
    alone: bool = False

    @property
    def n_words(self) -> int:
        return count_words(self.text)


def _norm(s: str) -> str:
    """Pentru comparații: fără diacritice, litere mici ("Dicționar" == "Dictionar")."""
    return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower().strip()


def make_context(title: str, section: str | None, vendor: str | None = None) -> str:
    """'Titlu document (Producător) · Secțiune': atașat fiecărui chunk la căutare și la embeddings.
    Părțile secțiunii care repetă titlul documentului sunt omise. Producătorul se adaugă dacă
    nu apare deja în titlu: într-o fișă tehnică numele lui e adesea doar în subsol, pe care
    curățarea îl scoate, și atunci la "are KMW camere HDCVI?" chunk-ul n-ar avea cum să răspundă."""
    head = title if not vendor or _norm(vendor) in _norm(title) else f"{title} ({vendor})"
    parts = [p for p in (section or "").split(" · ") if p and _norm(p) != _norm(title)]
    return " · ".join([head, *parts])


def _clean_heading(h: str) -> str:
    return re.sub(r"[*_`]+", "", h).strip()


def _is_table_title(body: str, next_body: str | None) -> bool:
    """Rând scurt, singur, urmat de un tabel: în fișele tehnice e titlul tabelului
    ("Camera", "Lens", "Video"), chiar dacă parserul nu l-a marcat cu #.
    Trebuie să înceapă cu o literă: "(720P)", continuarea unui rând de deasupra, nu e titlu."""
    return (next_body is not None and next_body.startswith("|") and body[:1].isalpha()
            and "\n" not in body and not body.startswith(("|", "•", "-", "*", "·", "–"))
            and len(body.split()) <= 6 and not body.rstrip().endswith((".", ",", ";", ":")))


def _is_short_title(body: str) -> bool:
    """Un rând singur, scurt, fără cifre și fără punct la final: "Port", "Recording Playback".
    La unele fișe, tabelul se pierde la extragere și numele grupelor rămân rânduri de text simplu."""
    return ("\n" not in body and len(body.split()) <= 4 and body[:1].isalpha()
            and not any(ch.isdigit() for ch in body) and not body.rstrip().endswith((".", ",", ";", ":")))


def _bold_heading(body: str) -> str | None:
    """Bloc format doar din 1-3 rânduri îngroșate scurte ("**Dimensions (mm[inch])**" ⏎ "**Panels**"):
    e un titlu pe care extractorul nu l-a marcat cu #. Întoarce ultimul rând. Ca la titlurile de
    tabel, trebuie să înceapă cu o literă și să nu se termine cu punct: "**_3849-PV-S5 series._**"
    e o notă, nu un titlu."""
    lines = [l.strip() for l in body.splitlines()]
    found = [BOLD_LINE.match(l) for l in lines]
    if not 1 <= len(lines) <= 3 or not all(found):
        return None
    titles = [m.group(1).strip() for m in found]
    if all(len(t.split()) <= 8 and t[:1].isalpha() and not t.endswith((".", ",", ";", ":")) for t in titles):
        return titles[-1]
    return None


# ---------------------------------------------------------------- glosar

def _glossary_terms(body: str, short_ok: bool = False) -> list[tuple[str, str]] | None:
    """Bloc-listă de forma "- ABF Auto Back Focus" ⏎ "  ABF (Auto Back Focus) este ..." -> [(termen, text)].

    E glosar dacă (aproape) toate elementele au un prim rând scurt (≤ 10 cuvinte, fără punct
    la final: termenul) urmat de cel puțin un rând de definiție (≥ 5 cuvinte). Altfel None: listele obișnuite
    (caracteristici, pași) rămân cum erau. Textul chunk-ului = termenul + definiția, fără liniuța de listă.
    O listă de 1-2 elemente (literele cu puțini termeni: "W" are doar WDR) e glosar doar cu short_ok, adică
    într-un document care are deja o listă-glosar lungă: în 31 de fișe tehnice există liste scurte care
    arată la fel ("- Smart H.265+" + o frază) și trebuie să rămână cum erau."""
    lines = body.splitlines()
    if not lines or not LIST_ITEM.match(lines[0]):
        return None
    items: list[str] = []                 # ca _units, dar și pentru o listă cu un singur element
    for line in lines:
        if LIST_ITEM.match(line) or not items:
            items.append(line)
        else:
            items[-1] += "\n" + line
    terms = []
    for item in items:
        first, *rest = item.splitlines()
        term = LIST_ITEM.sub("", first, count=1).strip()
        definition = " ".join(l.strip() for l in rest).strip()
        if (term and len(term.split()) <= 10 and term[:1].isalnum() and not term.endswith((".", ",", ";", ":"))
                and len(definition.split()) >= 5):
            terms.append((_clean_heading(term), f"{term}\n{definition}"))
    if len(items) >= 3:
        return terms if len(terms) >= 0.8 * len(items) else None
    return terms if short_ok and len(terms) == len(items) else None


# ---------------------------------------------------------------- tabele cu grupe (fișe tehnice)

def _cells(line: str) -> list[str]:
    s = line.strip()
    s = s[1:] if s.startswith("|") else s
    s = s[:-1] if s.endswith("|") else s
    return [c.strip() for c in s.split("|")]


def _is_separator(line: str) -> bool:
    """Rândul |---|---| de sub capul unui tabel Markdown."""
    s = line.strip()
    return s.startswith("|") and "-" in s and set(s) <= set("|-: ")


def _is_group_row(line: str) -> bool:
    """|Lens|| sau |Technical Specification||||||: doar prima celulă are text, scurt, cu literă la început."""
    if not line.strip().startswith("|") or _is_separator(line):
        return False
    c = _cells(line)
    return len(c) >= 2 and c[0][:1].isalpha() and len(c[0].split()) <= 6 and not any(c[1:])


def _group_header(name: str, ncols: int) -> list[str]:
    return ["|" + name + "|" * ncols, "|" + "|".join(["---"] * ncols) + "|"]


def _split_table_groups(body: str, group: str | None) -> list[tuple[str | None, str | None]]:
    """Un tabel -> [(grupa, sub-tabel)], tăiat la fiecare rând de grupă.

    Fiecare sub-tabel are ca cap rândul grupei. Capul pus de extractor rămâne cap doar dacă e
    el însuși un rând de grupă: altfel e primul rând de date (pymupdf4llm face cap din primul
    rând al oricărui tabel) și nu trebuie repetat în fiecare parte a unui tabel tăiat.
    group = grupa în care continuă tabelul (de pe pagina/coloana anterioară), sau None.
    Sub-tabel None = grupa nu are rânduri în acest bloc (doar schimbă grupa curentă).
    """
    lines = body.splitlines()
    if not group and not any(_is_group_row(l) for l in lines):
        # tabel obișnuit (fără grupe, nu continuă una): rămâne neatins, cu capul lui de coloane
        return [(None, body)]
    if len(lines) > 1 and _is_separator(lines[1]):
        ncols = len(_cells(lines[1]))
        lines = [lines[0]] + lines[2:]
    else:
        ncols = len(_cells(lines[0]))
    parts: list[tuple[str | None, list[str]]] = []
    cur_group, cur = group, (_group_header(group, ncols) if group else [])
    for line in lines:
        if _is_group_row(line):
            if cur:
                parts.append((cur_group, cur))
            cur_group = _cells(line)[0]
            cur = _group_header(cur_group, ncols)
        else:
            cur.append(line)
    if cur:
        parts.append((cur_group, cur))
    return [(g, "\n".join(ls) if any(not (_is_separator(l) or _is_group_row(l)) for l in ls) else None)
            for g, ls in parts]


def _continues_group(body: str) -> bool:
    """Tabelul începe cu un rând de date "|Etichetă|valoare|"? Atunci continuă grupa tabelului
    anterior (aceeași fișă, coloana sau pagina următoare). Resturile de desene ("||�����|",
    legenda panoului "|1|Power Switch|") nu continuă nimic."""
    first = next((l for l in body.splitlines() if not _is_separator(l)), "")
    c = _cells(first)
    return len(c) >= 2 and c[0][:1].isalpha() and any(c[1:])


def split_blocks(pages: list[tuple[int | None, str]]) -> list[Block]:
    """Textul paginilor -> blocuri separate de rânduri goale, fiecare cu pagina și secțiunea lui."""
    raw_blocks = []                       # (pagina, titluri găsite la începutul blocului, corp)
    for page, text in pages:
        for raw in re.split(r"\n\s*\n", text):
            lines = raw.strip().splitlines()
            headings = []
            while lines and (m := HEADING.match(lines[0].strip())):
                headings.append(_clean_heading(m.group(1)))
                lines = lines[1:]
            raw_blocks.append((page, headings, "\n".join(lines).strip()))

    # group = grupa ultimului tabel. Supraviețuiește textului dintre tabele: la fișele pe două
    # coloane, extractorul pune uneori coloana stângă a paginii 3 ("**Accessories**", poze) între
    # tabelul de pe pagina 2 și continuarea lui din dreapta, care e tot grupa "Network".
    # figures = suntem după un titlu îngroșat ("**Accessories**", "**Panels**"), în zona cu poze:
    # rândurile scurte de acolo sunt legende ("Bracket", "Junction Box"), nu titluri de grupă.
    blocks, section, group, figures = [], None, None, False
    # documentul are o listă-glosar lungă? atunci și listele de 1-2 termeni sunt glosar (vezi _glossary_terms)
    glossary_doc = any(_glossary_terms(body) for _, _, body in raw_blocks)
    for i, (page, headings, body) in enumerate(raw_blocks):
        # titlurile actualizează secțiunea curentă; nu devin blocuri separate
        for h in headings:
            section, group, figures = (h or section), None, False
        if not body:
            continue
        next_body = next((b for _, _, b in raw_blocks[i + 1:] if b), None)
        if _is_table_title(body, next_body):
            section = group = _clean_heading(body)       # "Video" deasupra tabelului = grupa lui
            continue
        if (h := _bold_heading(body)):
            section, figures = h, True
            continue
        if not figures and _is_short_title(body):
            # grupă rămasă text simplu ("Port"): devine secțiune, dar rămâne și în text
            section = group = body.strip()
            blocks.append(Block(page, section, body))
            continue
        if body.startswith("|"):
            figures = False
            for g, text in _split_table_groups(body, group if _continues_group(body) else None):
                if g:
                    section = group = g
                if text:
                    blocks.append(Block(page, section, text))
            continue
        if (terms := _glossary_terms(body, short_ok=glossary_doc)):
            blocks += [Block(page, term, text, alone=True) for term, text in terms]
            continue
        blocks.append(Block(page, section, body))
    return blocks


def _units(lines: list[str]) -> list[str]:
    """Grupează rândurile în unități care nu trebuie despărțite.

    Într-o listă, un element își ia cu el rândurile de continuare: într-un glosar,
    "- ABF Auto Back Focus" + rândul cu definiția rămân împreună. Altfel, fiecare rând
    e o unitate (ex: rândurile unui tabel).
    """
    if sum(bool(LIST_ITEM.match(l)) for l in lines) < 2:
        return lines
    units: list[str] = []
    for line in lines:
        if LIST_ITEM.match(line) or not units:
            units.append(line)
        else:
            units[-1] += "\n" + line
    return units


def _split_big(block: Block, max_words: int) -> list[Block]:
    """Un bloc mai mare decât max_words (ex: tabel sau listă lungă) se taie între unități
    (rânduri de tabel, elemente de listă), iar o unitate uriașă, pe cuvinte.

    La tabele, fiecare parte primește din nou capul de tabel, altfel valorile din partea a doua
    n-ar mai avea înțeles. După split_blocks, capul e mereu rândul grupei ("|Video||"): capul pus
    de extractor, de cele mai multe ori un rând de date, nu mai ajunge aici ca rând separat.
    """
    if block.words <= max_words:
        return [block]
    lines = block.text.splitlines()
    header: list[str] = []
    if len(lines) > 2 and lines[0].startswith("|") and set(lines[1]) <= set("|-: "):
        header, lines = lines[:2], lines[2:]
    pieces, cur = [], list(header)
    for unit in _units(lines):
        if len(cur) > len(header) and count_words("\n".join(cur + [unit])) > max_words:
            pieces.append("\n".join(cur))
            cur = list(header)
        cur.append(unit)
    if len(cur) > len(header):
        pieces.append("\n".join(cur))
    out = []
    for p in pieces:
        # o unitate uriașă (un singur rând/paragraf peste limită): o tăiem la fiecare max_words cuvinte
        starts = [m.start() for m in WORD.finditer(p)][::max_words] or [0]
        bounds = [0, *starts[1:], len(p)]
        out += [Block(block.page, block.section, p[a:b].strip(), block.alone) for a, b in zip(bounds, bounds[1:])]
    return out


def _overlap_tail(block: Block, overlap_words: int) -> Block | None:
    """Ultimele propoziții întregi dintr-un bloc de text, cel mult overlap_words cuvinte.

    Tabelele nu se repetă (capul de tabel e tratat în _split_big). Dacă ultima propoziție
    singură depășește limita, nu repetăm nimic, ca să nu începem chunk-ul cu o frază tăiată.
    """
    if overlap_words <= 0 or block.text.startswith("|"):
        return None
    if LIST_ITEM.match(block.text):
        # listă: repetăm ultimul element întreg (ex: pasul anterior dintr-o procedură), dacă e scurt
        last = _units(block.text.splitlines())[-1]
        return Block(block.page, block.section, last) if count_words(last) <= overlap_words else None
    sentences = [s for s in re.split(r"(?<=[.!?])\s+|\n+", block.text) if s.strip()]
    tail: list[str] = []
    for s in reversed(sentences):
        if count_words(" ".join([s] + tail)) > overlap_words:
            break
        tail.insert(0, s)
    return Block(block.page, block.section, " ".join(tail)) if tail else None


def _join(blocks: list[Block]) -> str:
    """Textul unui chunk. Continuarea unei grupe de tabel (bloc nou, același cap "|Port||") se
    lipește de tabelul de deasupra fără să-și mai repete capul."""
    out = ""
    for prev, b in zip([None, *blocks], blocks):
        lines = b.text.splitlines()
        if (prev is not None and b.section and prev.section == b.section and prev.text.startswith("|")
                and len(lines) > 2 and _is_group_row(lines[0]) and _cells(lines[0])[0] == b.section
                and _is_separator(lines[1])):
            out += "\n" + "\n".join(lines[2:])
        else:
            out += ("\n\n" if out else "") + b.text
    return out


def make_chunks(pages: list[tuple[int | None, str]], max_words: int = 250,
                overlap_words: int = 50, min_words: int = 60) -> list[Chunk]:
    blocks = [b for blk in split_blocks(pages) for b in _split_big(blk, max_words)]
    chunks: list[Chunk] = []
    cur: list[Block] = []

    def flush():
        if not cur:
            return
        sections = list(dict.fromkeys(b.section for b in cur if b.section))   # unice, în ordine
        pages_ = [b.page for b in cur if b.page is not None]
        chunks.append(Chunk(
            text=_join(cur),
            section=" · ".join(sections[:MAX_SECTIONS]) or None,
            page_start=min(pages_) if pages_ else None,
            page_end=max(pages_) if pages_ else None,
            alone=any(b.alone for b in cur),
        ))

    for b in blocks:
        if b.alone:                       # termen de glosar: chunk proprie, fără overlap
            flush()
            cur = [b]
            flush()
            cur = []
            continue
        cur_words = sum(x.words for x in cur)
        new_section = bool(cur) and b.section != cur[-1].section
        too_big = cur_words + b.words > max_words
        # începem un chunk nou dacă nu mai încape, sau la secțiune nouă (dacă chunk-ul are deja destul text)
        if cur and (too_big or (new_section and cur_words >= min_words)):
            flush()
            # overlap: doar dacă chunk-ul nou continuă aceeași secțiune (altfel subiectul e altul)
            tail = _overlap_tail(cur[-1], overlap_words) if not new_section else None
            # overlap-ul nu "consumă" din max_words: un chunk poate avea max_words + overlap_words
            cur = [tail] if tail and tail.words + b.words <= max_words + overlap_words else []
        cur.append(b)
    flush()

    # o ultimă chunk foarte mică (ex: "Nu găsești termenul căutat?") se lipește de cea anterioară
    if (len(chunks) >= 2 and chunks[-1].n_words < min_words // 2 and not (chunks[-1].alone or chunks[-2].alone)
            and chunks[-2].n_words + chunks[-1].n_words <= max_words + overlap_words):
        last, prev = chunks.pop(), chunks[-1]
        prev.text += "\n\n" + last.text
        # secțiunea rămâne a chunk-ului anterioare: un chunk atât de mică e de obicei text de interfață
        pages = [p for p in (prev.page_start, prev.page_end, last.page_start, last.page_end) if p is not None]
        prev.page_start, prev.page_end = (min(pages), max(pages)) if pages else (None, None)
    return chunks

"""Curățarea textului extras, înainte de împărțirea în chunks."""
import re
from collections import Counter

# linii care conțin doar un număr de pagină: "12", "Page 3 of 40", "Pagina 3 din 40", "3/40"
PAGE_NUMBER = re.compile(r"^\s*(page|pagina|pag\.)?\s*\d+\s*((/|of|din)\s*\d+)?\s*$", re.IGNORECASE)
# rând de cuprins: "**7.1 Live Page.............. 112**" (titlu, puncte de umplere, număr de pagină).
# Chunk-urile din cuprins conțin doar titluri: seamănă cu multe întrebări, dar nu răspund la niciuna.
TOC_LINE = re.compile(r"^.*\S\s*\.{5,}\s*([0-9]+|[IVXivx]+)\W*$")
# rând care e doar adresa unui site: subsolul "www.dahuasecurity.com" (uneori **îngroșat**).
# remove_repeated_lines păstrează prima apariție a fiecărei linii repetate (pentru titlul fișei),
# deci subsolul ar rămâne pe pagina 1, iar la fișele de 2 pagini pe ambele. Acolo devenea
# „titlul” tabelului de specificații (rând scurt urmat de tabel) și secțiunea a 31% din chunks.
# Doar domeniul gol: o adresă cu cale (link de descărcare dintr-un manual) rămâne.
SITE_LINE = re.compile(r"^\s*(\*\*)?\s*(https?://)?www\.[\w-]+(\.[\w-]+)+/?\s*(\*\*)?\s*$", re.IGNORECASE)
# texte de interfață pe care trafilatura le ia drept conținut (căutarea și îndemnul de la finalul unui
# dicționar web). Fără ele, ultima chunk a dicționarului KMW era „Nu găsești termenul căutat? Echipa de
# suport tehnic îți explică...”, lipită de definiția „Zoom optic”. Se scot doar aceste propoziții.
WEB_UI = [re.compile(p, re.IGNORECASE | re.MULTILINE) for p in (
    r"\s*Caută un termen sau alege o literă\.",
    r"^Nu am găsit termeni care să conțină.*$",
    r"^#+\s*Nu găsești termenul căutat\?\s*$",
    r"^Echipa de suport tehnic îți explică orice specificație.*$",
)]


def _norm(line: str) -> str:
    # "Pagina 3 din 40" și "Pagina 7 din 40" devin același șablon
    return re.sub(r"\d+", "#", line.strip().lower())


def remove_repeated_lines(pages: list[str], min_ratio: float = 0.5, min_pages: int = 3) -> list[str]:
    """Elimină antetele și subsolurile: linii scurte care apar pe majoritatea paginilor.

    Prima apariție rămâne: la fișele Dahua, „antetul” e chiar titlul fișei („## Lite Series |
    DHI-NVR2104-S3”), adică seria și codul produsului. Scos de peste tot, documentul ar pierde
    singurul loc unde scrie ce fel de produs e. Doar repetițiile de pe paginile următoare dispar.
    Subsolul cu adresa site-ului nu trebuie păstrat nici o dată: îl scoate SITE_LINE, în clean_text.
    Liniile de tabel (încep cu '|') sunt excluse: separatorii de tabel se repetă legitim.
    """
    if len(pages) < min_pages:
        return pages
    counts: Counter[str] = Counter()
    for p in pages:
        counts.update({_norm(l) for l in p.splitlines()
                       if 0 < len(l.strip()) <= 120 and not l.lstrip().startswith("|")})
    repeated = {l for l, c in counts.items() if c / len(pages) >= min_ratio}
    seen: set[str] = set()
    out = []
    for p in pages:
        kept = []
        for l in p.splitlines():
            key = _norm(l)
            if key in repeated:
                if key in seen:
                    continue
                seen.add(key)
            kept.append(l)
        out.append("\n".join(kept))
    return out


PLACEHOLDER_CELL = re.compile(r"^Col\d+$")                   # antete false puse de parser
SEPARATOR_ROW = re.compile(r"^\|?(\s*:?-{3,}:?\s*\|)*\s*:?-{3,}:?\s*\|?$")


def _table_cells(line: str) -> list[str]:
    s = line.strip()
    s = s[1:] if s.startswith("|") else s
    s = s[:-1] if s.endswith("|") else s
    return [c.strip() for c in s.split("|")]


def _fix_row(cells: list[str]) -> list[str]:
    """Repară un rând de tabel stricat de celulele unite (merged cells).

    Parserul repetă conținutul unei celule unite în fiecare coloană acoperită:
    |Lens Mount|Lens Mount|M16|M16|M16|M16|  ->  |Lens Mount|M16|
    Comprimăm doar repetițiile de la începutul și de la sfârșitul rândului; cele din mijloc
    pot fi valori reale identice pentru coloane diferite (ex: două modele, aceeași lentilă).
    """
    cells = [c for c in cells if not PLACEHOLDER_CELL.match(c)]
    while len(cells) > 1 and cells[0] and cells[0] == cells[1]:
        cells.pop(1)
    while len(cells) > 1 and cells[-1] and cells[-1] == cells[-2]:
        cells.pop()
    while len(cells) > 1 and cells[-1] == "":
        cells.pop()
    return cells


def _merge_rows(rows: list[list[str]]) -> list[list[str]]:
    """Lipește la loc rândurile unei celule cu mai multe rânduri de text, rupte de parser.

    Cu table_strategy="lines", fiecare rând de text dintr-o celulă înaltă devine un rând de tabel:
        ||Main stream: 2688×1520 @ (1–20 fps)/2560× <br>|   <- „<br>” la final: continuă în jos
        |Video Frame Rate|Video Frame Rate|                <- eticheta, duplicată în coloana valorii
        |Video Frame Rate|fps)<br>|
        |||                                                <- rând gol: celula continuă dedesubt
        ||stream; for multiple streams, the values will be<br>|
        ||<br>(352× 288/352× 240)|                          <- „<br>” la început: vine de sus
    Rânduri cu aceeași etichetă, dar fără semne de continuare, rămân separate (ex. DORI Distance).
    """
    out: list[list[str]] = []                 # [eticheta, valoare1, valoare2, ...]
    pending: list[list[str]] = []             # rânduri fără etichetă care aparțin etichetei următoare
    open_tail = prev_down = prev_dup = prev_labeled = False

    def add(target: list[str], vals: list[str]):
        for k, v in enumerate(vals, start=1):
            if not v:
                continue
            if k >= len(target):
                target.extend([""] * (k - len(target) + 1))
            target[k] = f"{target[k]}<br>{v}" if target[k] else v

    for cells in rows:
        lab = "" if PLACEHOLDER_CELL.match(cells[0]) else cells[0]
        vals = [v for v in cells[1:]]
        if not lab and not any(vals):                       # |||
            open_tail = bool(out)
            continue
        dup = bool(lab) and all(v in ("", lab) for v in vals)
        up = any(v.startswith("<br>") for v in vals)
        down = any(v.endswith("<br>") for v in vals)
        vals = [re.sub(r"^(<br>\s*)+|(\s*<br>)+$", "", v) for v in vals]
        if not lab:
            if out and (up or open_tail or (prev_labeled and prev_down)):
                add(out[-1], vals)
            else:
                pending.append(vals)
        else:
            if out and lab == out[-1][0] and not pending and (prev_down or prev_dup or dup):
                if not dup:
                    add(out[-1], vals)
            else:
                # rândurile fără etichetă de deasupra se lipesc de aceasta doar dacă și ea face parte
                # dintr-o celulă ruptă (etichetă duplicată sau text care continuă în jos); altfel
                # rămân rânduri separate (ex. continuarea unui tabel de pe pagina anterioară)
                if pending and not (dup or down):
                    out += [[""] + p for p in pending]
                    pending = []
                row = [lab]
                for p in pending:
                    add(row, p)
                if not dup:
                    add(row, vals)
                out.append(row)
                pending = []
            open_tail = False
        prev_down, prev_dup, prev_labeled = down, dup, bool(lab)
    if pending:
        if out:
            for p in pending:
                add(out[-1], p)
        else:
            out = [[""] + p for p in pending]
    return out


def merge_split_rows(text: str) -> str:
    """Aplică _merge_rows fiecărui tabel Markdown din text (înainte de tratarea lui <br>)."""
    lines, out, i = text.splitlines(), [], 0
    while i < len(lines):
        if not lines[i].lstrip().startswith("|"):
            out.append(lines[i])
            i += 1
            continue
        j = i
        while j < len(lines) and lines[j].lstrip().startswith("|"):
            j += 1
        rows = [_table_cells(l) for l in lines[i:j] if not SEPARATOR_ROW.match(l.strip())]
        merged = _merge_rows(rows)
        if merged:
            width = max(len(r) for r in merged)
            fmt = lambda r: "|" + "|".join(r + [""] * (width - len(r))) + "|"
            out += [fmt(merged[0]), "|" + "|".join(["---"] * width) + "|", *map(fmt, merged[1:])]
        i = j
    return "\n".join(out)


def normalize_tables(text: str) -> str:
    """Rescrie fiecare tabel Markdown: rânduri reparate, goale eliminate, același număr de coloane."""
    lines, out, i = text.splitlines(), [], 0
    while i < len(lines):
        if not lines[i].lstrip().startswith("|"):
            out.append(lines[i])
            i += 1
            continue
        j = i
        while j < len(lines) and lines[j].lstrip().startswith("|"):
            j += 1
        rows = [_fix_row(_table_cells(l)) for l in lines[i:j] if not SEPARATOR_ROW.match(l.strip())]
        rows = [r for r in rows if any(r)]
        if rows:
            width = max(len(r) for r in rows)
            fmt = lambda r: "|" + "|".join(r + [""] * (width - len(r))) + "|"
            out += [fmt(rows[0]), "|" + "|".join(["---"] * width) + "|", *map(fmt, rows[1:])]
        i = j
    return "\n".join(out)


def clean_text(text: str) -> str:
    # diacritice românești: ş/ţ cu sedilă -> ș/ț cu virgulă (altfel căutarea nu le potrivește)
    text = text.translate(str.maketrans("şţŞŢ", "șțȘȚ"))
    # ligaturi tipografice din PDF-uri: în "Speciﬁcation", „ﬁ” e un singur caracter și cuvântul
    # nu s-ar potrivi cu „specification” scris de utilizator (le au fișele Dahua de interfoane)
    text = text.translate(str.maketrans({"\ufb00": "ff", "\ufb01": "fi", "\ufb02": "fl",
                                         "\ufb03": "ffi", "\ufb04": "ffl"}))
    # buline desenate cu fonturi Symbol/Wingdings: caractere din zona privată Unicode (U+E000–U+F8FF),
    # ex. „” (U+F09E) la fișele Dahua. La început de rând devin listă Markdown, în rest dispar.
    text = re.sub(r"^[ \t]*[\ue000-\uf8ff]+[ \t]*", "- ", text, flags=re.MULTILINE)
    text = re.sub(r"[\ue000-\uf8ff]", "", text)
    # buline ca text: \u201e**\u00b7** H.265 codec...\u201d (bulina \u00eengro\u0219at\u0103, la KMW \u0219i la multe fi\u0219e Dahua) -> \u201e- \u201d,
    # altfel acela\u0219i r\u00e2nd apare \u00een dou\u0103 forme \u0219i nu mai e recunoscut ca identic
    text = re.sub(r"^[ \t]*(\*\*)?[\u00b7\u2022\u25aa\u25cf\u25c6\u25a0](\*\*)?[ \t]*", "- ", text, flags=re.MULTILINE)
    text = text.replace("\u00ad", "")                        # cratimă invizibilă (soft hyphen)
    # resturi din paginile web: trimiteri bibliografice, tag-uri HTML, butoane "[edit]"
    text = re.sub(r"<sup>.*?</sup>", "", text, flags=re.DOTALL)
    for p in WEB_UI:
        text = p.sub("", text)
    text = merge_split_rows(text)                             # celule înalte rupte în mai multe rânduri
    # rând nou în celulă de tabel (<br>). După cratimă e un cod sau un cuvânt compus rupt pe două
    # rânduri: "DH-IPC-<br>H3DP-3F" -> "DH-IPC-H3DP-3F" (cu spațiu, căutarea după cod n-ar mai merge).
    # La fel "V2.860.R.<br>250415" (versiune). În rest, <br> devine spațiu.
    text = re.sub(r"-<br\s*/?>\s*(?=\w)", "-", text, flags=re.IGNORECASE)
    text = re.sub(r"(?<=[A-Z0-9]\.)<br\s*/?>\s*(?=\d)", "", text, flags=re.IGNORECASE)
    text = re.sub(r"<br\s*/?>", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"</?[a-zA-Z][^>]*>", "", text)
    text = re.sub(r"\\?\[(edit|modificare|modificare sursă)\\?\]", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\\([\[\]()_*#<>])", r"\1", text)          # caractere "escapate" de Markdown
    text = normalize_tables(text)
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)              # cuvinte despărțite la capăt de rând
    lines = [l for l in text.splitlines()
             if not (PAGE_NUMBER.match(l) or TOC_LINE.match(l) or SITE_LINE.match(l))]
    text = "\n".join(re.sub(r"[ \t]+", " ", l).rstrip() for l in lines)
    text = re.sub(r"\n{3,}", "\n\n", text)                    # maxim un rând gol consecutiv
    return text.strip()


def clean_pages(pages: list[tuple[int | None, str]]) -> list[tuple[int | None, str]]:
    numbers = [n for n, _ in pages]
    texts = remove_repeated_lines([t for _, t in pages])
    return [(n, clean_text(t)) for n, t in zip(numbers, texts)]

"""Lista produselor Dahua de pe kmw.ro, cu documentele PDF de pe pagina fiecărui produs.

Rezultat: data/kmw_dahua_produse.csv (separator ';', se deschide direct în Excel),
câte un rând pentru fiecare pereche produs + PDF; produsele fără PDF apar cu url_pdf gol.

Rulare (din rădăcina proiectului, cu venv activ):
    python scripts/kmw_lista_produse.py                      # parcurge site-ul (~10 minute)
    python scripts/kmw_lista_produse.py --din-json lista.json  # doar refacerea CSV-ului

Site-ul e parcurs politicos: o cerere la ~0,7 secunde, conform robots.txt
(care interzice doar /cs-admin și listele de favorite).
"""
import argparse
import csv
import html
import json
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

BASE = "https://www.kmw.ro/"
PAUZA = 0.7          # secunde între cereri
PAGINI_LISTA = 24    # câte pagini are lista marci/dahua (decembrie 2026)


def descarca(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    for _ in range(3):
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.read().decode("utf-8", "replace")
        except Exception as e:
            print("reîncerc", url, e)
            time.sleep(3)
    return ""


def linkuri_produse() -> list[str]:
    """Paginile de produs din lista marci/dahua (/pag-2 ... /pag-24)."""
    produse: list[str] = []
    for p in range(1, PAGINI_LISTA + 1):
        pagina = descarca(BASE + "marci/dahua" + ("" if p == 1 else f"/pag-{p}"))
        for h in re.findall(r'href="([^"]+\.html)"', pagina):
            h = h.lstrip("/")
            if "dahua" in h and "/" in h and not h.startswith(("articole", "http")) and h not in produse:
                produse.append(h)
        print(f"pagina {p}: {len(produse)} produse", flush=True)
        time.sleep(PAUZA)
    return produse


def citeste_produs(cale: str) -> dict:
    """Titlul produsului și PDF-urile de pe pagina lui (secțiunea „Manuale”)."""
    pagina = descarca(BASE + cale)
    m = re.search(r"<h1[^>]*>(.*?)</h1>", pagina, re.S)
    titlu = html.unescape(re.sub(r"<[^>]+>", "", m.group(1))).strip() if m else ""
    pdfs: list[tuple[str, str]] = []
    for a in re.finditer(r'<a[^>]+href="([^"]+\.pdf)"[^>]*>(.*?)</a>', pagina, re.S | re.I):
        url = urllib.parse.urljoin(BASE, html.unescape(a.group(1)))
        if url not in [u for u, _ in pdfs]:
            pdfs.append((url, html.unescape(re.sub(r"<[^>]+>", " ", a.group(2))).strip()))
    return {"product_url": BASE + cale, "category_path": cale.rsplit("/", 1)[0],
            "title": titlu, "pdfs": pdfs}


def tip_pdf(url: str) -> str:
    """Tipul documentului, după numele fișierului.

    KMW pune de obicei două PDF-uri: „<MODEL> - fisa tehnica-<id>-.pdf” (fișa Dahua, în engleză)
    și „<MODEL>-<id>-.pdf”, care la exemplele verificate era declarația de conformitate UE.
    """
    nume = urllib.parse.unquote(url.rsplit("/", 1)[-1]).lower()
    if "fisa" in nume or "datasheet" in nume:
        return "fisa_tehnica"
    if "manual" in nume or "ghid" in nume or "quick" in nume:
        return "manual"
    return "altul"


def scrie_csv(produse: list[dict], cale: Path) -> int:
    n = 0
    with cale.open("w", encoding="utf-8-sig", newline="") as f:     # BOM: diacritice corecte în Excel
        w = csv.writer(f, delimiter=";")
        w.writerow(["categorie_kmw", "produs", "url_produs", "url_pdf", "tip_pdf"])
        for p in produse:
            for url, _text in p["pdfs"] or [("", "")]:
                w.writerow([p["category_path"], p["title"], p["product_url"], url,
                            tip_pdf(url) if url else ""])
                n += 1
    return n


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--din-json", help="refă CSV-ul dintr-o listă salvată, fără să parcurgă site-ul")
    ap.add_argument("--json", default="data/kmw_dahua_produse.json", help="unde se salvează lista brută")
    ap.add_argument("--csv", default="data/kmw_dahua_produse.csv")
    args = ap.parse_args()

    if args.din_json:
        produse = json.loads(Path(args.din_json).read_text(encoding="utf-8"))
    else:
        produse = []
        for i, cale in enumerate(linkuri_produse(), 1):
            produse.append(citeste_produs(cale))
            if i % 25 == 0:
                print(f"produs {i}", flush=True)
            time.sleep(PAUZA)
    Path(args.json).write_text(json.dumps(produse, ensure_ascii=False, indent=1), encoding="utf-8")
    n = scrie_csv(produse, Path(args.csv))
    print(f"{len(produse)} produse, {n} rânduri -> {args.csv}")


if __name__ == "__main__":
    main()

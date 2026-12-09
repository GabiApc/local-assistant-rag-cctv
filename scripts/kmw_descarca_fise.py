"""Descarcă fișele tehnice Dahua de pe kmw.ro (din data/kmw_dahua_produse.csv) și le adaugă în manifest.

Ce intră: doar PDF-urile de tip „fisa_tehnica” (fără declarațiile de conformitate UE), din cele
4 categorii ale proiectului. Un model care e deja în manifest (de ex. luat de pe site-ul Dahua)
nu se mai descarcă a doua oară.

Rulare (din rădăcina proiectului, cu venv activ):
    python scripts/kmw_descarca_fise.py              # descarcă + adaugă în manifest
    python scripts/kmw_descarca_fise.py --doar-lista # arată ce ar descărca, fără să descarce
Apoi ingestia: docker compose exec backend python -m app.ingestion
"""
import argparse
import csv
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LISTA = ROOT / "data" / "kmw_dahua_produse.csv"
MANIFEST = ROOT / "data" / "manifest.csv"
RAW = ROOT / "data" / "raw"
PAUZA = 0.5
COLUMNS = ["source_type", "uri", "source_url", "title", "vendor", "category", "doc_type", "language"]
# modele scoase din corpus după verificare (cheia = codul modelului, fără DH-/DHI-)
EXCLUSE = {
    "NVR5816-R-16P-4KS2E": "fișa de pe KMW e în portugheză",
    "NVR5832-R-16P-4KS2E": "fișa de pe KMW e în portugheză",
    "IPC-HFW1839TC-A-IL": "pe KMW are fișa camerei IPC-HFW1639TC-A-IL (6MP), nu pe a ei",
    # PDF identic cu al altui model din corpus (o singură fișă pentru ambele variante)
    "VTH5321GW-W": "aceeași fișă ca VTH5321GB-W",
    "VTH2621GW-P": "aceeași fișă ca VTH2621G-P",
    "VTH2621GW-WP": "aceeași fișă ca VTH2621G-WP",
    "ITC413-PW4D-IZ3": "aceeași fișă ca ITC413-PW4D-IZ1 (fișa seriei)",
    "IPC-HDW1839T-A-IL-BLACK": "aceeași fișă ca IPC-HDW1839T-A-IL (text identic)",
    "IPC-HDW2649TM-S-IL-BLACK": "aceeași fișă ca IPC-HDW2649TM-S-IL (text identic)",
    "IPC-HFW1639TC-A-IL-BLACK": "aceeași fișă ca IPC-HFW1639TC-A-IL (text identic)",
    "IPC-HDW1639T-A-IL-BLACK": "aceeași fișă ca IPC-HDW1639T-A-IL (text identic)",
    "IPC-HFW2449T-AS-IL-BLACK": "aceeași fișă ca IPC-HFW2449T-AS-IL (text identic)",
}


def categorie(cale_kmw: str) -> str | None:
    """Categoria din proiect pentru o categorie KMW (None = nu intră în corpus)."""
    if cale_kmw.startswith("camere-ip/"):
        return "camere"
    if cale_kmw.startswith("nvr-network-video-recorder"):
        return "nvr"
    if cale_kmw.startswith("echipamente-de-retea/switch-retea"):
        return "switch"
    if cale_kmw.startswith(("videointerfoane/post-exterior", "videointerfoane/post-interior")):
        return "interfoane"
    return None                     # accesorii de montaj, fibră, DVR, control acces etc.


def model_din_url(url: str) -> str:
    """'.../IPC-HFW2649T-ZAS-IL - fisa tehnica-11765-.pdf' -> 'IPC-HFW2649T-ZAS-IL'."""
    nume = urllib.parse.unquote(url.rsplit("/", 1)[-1])
    return re.split(r"\s*-\s*fi[sș]a", nume, flags=re.IGNORECASE)[0].strip()


def cheie(model: str) -> str:
    """Forma de comparat a unui cod de model: fără prefixul DH-/DHI-, litere mari."""
    return re.sub(r"^DHI?-", "", model.strip().upper())


def nume_fisier(model: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", model).strip("_") + "_fisa_tehnica.pdf"


def citeste_manifest() -> list[dict]:
    if not MANIFEST.exists():
        return []
    return list(csv.DictReader(MANIFEST.read_text(encoding="utf-8-sig").splitlines(), delimiter=";"))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--doar-lista", action="store_true")
    args = ap.parse_args()

    manifest = citeste_manifest()
    # un titlu poate numi mai multe modele: „VTH5321GB-W / VTH5321GW-W”
    in_manifest = {cheie(t) for r in manifest if r.get("title") for t in r["title"].split(" / ")}
    uri_existente = {r["uri"] for r in manifest}

    selectate, vazute = [], set()
    for r in csv.DictReader(LISTA.read_text(encoding="utf-8-sig").splitlines(), delimiter=";"):
        cat = categorie(r["categorie_kmw"])
        if r["tip_pdf"] != "fisa_tehnica" or cat is None:
            continue
        model = model_din_url(r["url_pdf"])
        k = cheie(model)
        if k in in_manifest or k in vazute or k in EXCLUSE:   # deja în corpus, dublură sau exclus
            continue
        vazute.add(k)
        selectate.append((cat, model, r["url_pdf"]))

    print(f"{len(selectate)} fișe noi de descărcat")
    for cat in ("camere", "nvr", "switch", "interfoane"):
        print(f"  {cat}: {sum(1 for s in selectate if s[0] == cat)}")
    if args.doar_lista:
        return

    noi = []
    for i, (cat, model, url) in enumerate(selectate, 1):
        uri = f"pdfs/{cat}/{nume_fisier(model)}"
        dest = RAW / uri
        url_enc = urllib.parse.quote(url, safe=":/")
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            try:
                req = urllib.request.Request(url_enc, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=120) as resp:
                    data = resp.read()
            except Exception as e:
                print(f"[{i}/{len(selectate)}] EROARE {model}: {e}")
                continue
            if not data.startswith(b"%PDF"):
                print(f"[{i}/{len(selectate)}] NU E PDF: {model}")
                continue
            dest.write_bytes(data)
            time.sleep(PAUZA)
        print(f"[{i}/{len(selectate)}] {uri} ({dest.stat().st_size / 1e6:.1f} MB)", flush=True)
        if uri not in uri_existente:
            noi.append({"source_type": "pdf", "uri": uri, "source_url": url_enc, "title": model,
                        "vendor": "Dahua", "category": cat, "doc_type": "fisa_tehnica", "language": "en"})

    with MANIFEST.open("w", encoding="utf-8-sig", newline="") as f:     # BOM + ';' pentru Excel
        w = csv.DictWriter(f, fieldnames=COLUMNS, delimiter=";", extrasaction="ignore")
        w.writeheader()
        w.writerows(manifest + noi)
    print(f"manifest: {len(manifest)} existente + {len(noi)} noi = {len(manifest) + len(noi)}")


if __name__ == "__main__":
    main()

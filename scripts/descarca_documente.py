"""Descarcă PDF-urile din manifest după o clonare nouă (ele nu sunt în repository: drepturi de autor).

Pentru fiecare rând din data/manifest.csv: dacă data/raw/<uri> lipsește, îl descarcă de la linkul din
coloana source_url. Fișierele care există deja nu se ating, deci scriptul se poate rula de mai multe ori.
Folosește doar biblioteca standard Python: merge din venv sau din orice Python 3.

Rulare (din rădăcina proiectului):
    python scripts/descarca_documente.py              # descarcă ce lipsește
    python scripts/descarca_documente.py --doar-lista # arată ce lipsește, fără să descarce
Apoi ingestia: docker compose exec backend python -m app.ingestion
"""
import argparse
import csv
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data" / "manifest.csv"
RAW = ROOT / "data" / "raw"
PAUZA = 0.5          # secunde între descărcări, ca să nu încărcăm serverele


def descarca(url: str) -> bytes:
    url = urllib.parse.quote(url, safe=":/?=&%")           # linkurile KMW au spații în nume
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = resp.read()
    if not data.startswith(b"%PDF"):
        raise RuntimeError("serverul nu a trimis un PDF")
    return data


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--doar-lista", action="store_true", help="doar arată ce lipsește")
    args = ap.parse_args()

    randuri = list(csv.DictReader(MANIFEST.read_text(encoding="utf-8-sig").splitlines(), delimiter=";"))
    pdf = [r for r in randuri if r["source_type"] == "pdf"]
    lipsa = [r for r in pdf if not (RAW / r["uri"]).exists()]
    fara_link = [r for r in lipsa if not r["source_url"]]
    de_luat = [r for r in lipsa if r["source_url"]]
    print(f"manifest: {len(pdf)} PDF-uri · există deja {len(pdf) - len(lipsa)} · de descărcat {len(de_luat)}")
    for r in fara_link:
        print(f"  fără link în manifest, nu se poate descărca: {r['uri']}")
    if args.doar_lista:
        for r in de_luat:
            print(f"  {r['uri']}")
        return

    erori = []
    for i, r in enumerate(de_luat, 1):
        dest = RAW / r["uri"]
        try:
            data = descarca(r["source_url"])
        except Exception as e:
            erori.append(r["uri"])
            print(f"[{i}/{len(de_luat)}] EROARE {r['uri']}: {e}", flush=True)
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        print(f"[{i}/{len(de_luat)}] {r['uri']} ({len(data) / 1e6:.1f} MB)", flush=True)
        time.sleep(PAUZA)

    print(f"gata: {len(de_luat) - len(erori)} descărcate, {len(erori)} erori, {len(fara_link)} fără link")
    if erori or fara_link:
        sys.exit(1)


if __name__ == "__main__":
    main()

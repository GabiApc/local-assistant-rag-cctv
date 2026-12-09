"""Cât de bine se extrag și se curăță fișele tehnice: măsurători pe tot corpusul (criteriul „Preprocesare”).

Fiecare PDF din manifest trece prin mai multe motoare de extragere (vezi backend/app/ingestion/extract.py)
și apoi prin curățare (clean.py). Pentru fiecare document și motor măsurăm:

  acoperire       ce parte din cuvintele PDF-ului (textul simplu al paginii) se regăsește în Markdown
  numere          la fel, dar doar pentru valori numerice („63.6”, „2688”, „12”): o fișă tehnică e
                  în mare parte numere, iar o zecimală pierdută („63.6 m” -> „636 m”) e o eroare gravă
  in_tabele       ce parte din cuvintele extrase stau în tabele Markdown (structura păstrată)
  recuperat       doar la „columns”: ce parte din cuvinte a fost adăugată de recover_missing_lines,
                  ca text simplu (fără structură). Acoperirea lui „columns” include și aceste cuvinte!
  acoperire_curat acoperirea după curățare (curățarea nu trebuie să scoată conținut util)
  zgomot_ramas    resturi pe care curățarea trebuia să le scoată: <br>, tag-uri HTML, ligaturi,
                  caractere din zona privată Unicode, antete false „Col1”, ş/ţ cu sedilă
  secunde         timpul de extragere

Rulare (din rădăcina proiectului, cu venv activ):
    python scripts/evaluare_extragere.py                         # classic, lines, columns
    python scripts/evaluare_extragere.py --motoare classic columns layout --limita 20
Rezultat: reports/extragere/rezultate.csv (un rând pe document × motor), rezumat afișat la final,
plus textul extras și curățat în data/extracted/<document>__<motor>/ (1_brut.md, 2_curatat.md).
"""
import argparse
import csv
import re
import statistics
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

DATA = ROOT / "data"
OUT = ROOT / "reports" / "extragere"
NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
NOISE = {
    "br": re.compile(r"<br\s*/?>", re.I),
    "html": re.compile(r"</?[a-zA-Z][^>]*>"),
    "ligaturi": re.compile(r"[ﬀ-ﬄ]"),
    "pua": re.compile(r"[-]"),
    "col_n": re.compile(r"\|\s*Col\d+\s*\|"),
    "sedila": re.compile(r"[şţŞŢ]"),
}


def _overlap(src: Counter, found: Counter) -> tuple[int, int]:
    return sum(min(c, found[w]) for w, c in src.items()), sum(src.values())


def _table_words(text: str) -> int:
    return sum(len(re.findall(r"\w+", l)) for l in text.splitlines() if l.lstrip().startswith("|"))


def masoara(uri: str, engine: str) -> dict:
    """Extrage + curăță un document și întoarce măsurătorile (rulează într-un proces separat)."""
    import pymupdf
    from app.ingestion import extract as ex_mod
    from app.ingestion.clean import clean_pages
    from app.ingestion.preview import pages_to_md, slugify

    # numărăm cuvintele adăugate de recover_missing_lines (doar motorul „columns” îl folosește)
    added = [0]
    original = ex_mod.recover_missing_lines

    def spy(page, md):
        out = original(page, md)
        added[0] += max(0, len(re.findall(r"\w+", ex_mod._norm(out))) - len(re.findall(r"\w+", ex_mod._norm(md))))
        return out

    ex_mod.recover_missing_lines = spy
    t0 = time.perf_counter()
    try:
        ex = ex_mod.extract_pdf(DATA / "raw" / uri, engine)
    except Exception as e:
        return {"uri": uri, "motor": engine, "eroare": f"{type(e).__name__}: {e}"}
    finally:
        ex_mod.recover_missing_lines = original
    secs = time.perf_counter() - t0
    clean = clean_pages(ex.pages)

    w_src, w_raw, w_clean, n_src, n_raw, n_clean = Counter(), Counter(), Counter(), Counter(), Counter(), Counter()
    with pymupdf.open(DATA / "raw" / uri) as doc:
        for (pno, raw), (_, cl) in zip(ex.pages, clean):
            src = ex_mod._norm(doc[pno - 1].get_text())
            w_src.update(re.findall(r"\w+", src)); n_src.update(NUMBER.findall(src))
            r, c = ex_mod._norm(raw), ex_mod._norm(cl)
            w_raw.update(re.findall(r"\w+", r)); n_raw.update(NUMBER.findall(r))
            w_clean.update(re.findall(r"\w+", c)); n_clean.update(NUMBER.findall(c))

    raw_text = "\n".join(t for _, t in ex.pages)
    clean_text = "\n".join(t for _, t in clean)
    words_raw = len(re.findall(r"\w+", ex_mod._norm(raw_text)))
    words_clean = len(re.findall(r"\w+", ex_mod._norm(clean_text)))
    ratio = lambda a: round(a[0] / a[1], 4) if a[1] else 1.0

    folder = DATA / "extracted" / f"{slugify(uri)}__{engine}"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "1_brut.md").write_text(pages_to_md(ex.pages), encoding="utf-8")
    (folder / "2_curatat.md").write_text(pages_to_md(clean), encoding="utf-8")

    noise = {k: len(rx.findall(clean_text)) for k, rx in NOISE.items()}
    return {
        "uri": uri, "motor": engine, "pagini": ex.n_pages, "secunde": round(secs, 2),
        "cuvinte_pdf": sum(w_src.values()), "cuvinte_brut": words_raw, "cuvinte_curat": words_clean,
        "acoperire": ratio(_overlap(w_src, w_raw)),
        "numere": ratio(_overlap(n_src, n_raw)),
        "in_tabele": round(_table_words(clean_text) / words_clean, 4) if words_clean else 0.0,
        "recuperat": round(added[0] / words_raw, 4) if words_raw else 0.0,
        "acoperire_curat": ratio(_overlap(w_src, w_clean)),
        "numere_curat": ratio(_overlap(n_src, n_clean)),
        "pagini_slabe": len(ex.quality["low_pages"]), "pagini_goale": len(ex.quality["empty_pages"]),
        "zgomot_ramas": sum(noise.values()), **{f"zg_{k}": v for k, v in noise.items()},
        "eroare": "",
    }


def rezumat(rows: list[dict], engines: list[str]):
    ok = [r for r in rows if not r.get("eroare")]
    cols = [("acoperire", "acoperire"), ("numere", "numere"), ("in_tabele", "în tabele"),
            ("recuperat", "recuperat"), ("acoperire_curat", "acop. după curățare"),
            ("numere_curat", "numere după curățare")]
    print(f"\n{'motor':<9}" + "".join(f"{t:>22}" for _, t in cols) + f"{'<97% acop.':>12}{'sec/doc':>9}")
    for e in engines:
        rs = [r for r in ok if r["motor"] == e]
        if not rs:
            continue
        cells = "".join(f"{statistics.mean(r[c] for r in rs):>22.1%}" for c, _ in cols)
        low = sum(r["acoperire"] < 0.97 for r in rs)
        print(f"{e:<9}{cells}{low:>12}{statistics.mean(r['secunde'] for r in rs):>9.1f}")
    errs = [r for r in rows if r.get("eroare")]
    if errs:
        print(f"\n{len(errs)} erori:")
        for r in errs:
            print(f"  {r['motor']} {r['uri']}: {r['eroare']}")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--motoare", nargs="+", default=["classic", "lines", "columns"])
    ap.add_argument("--limita", type=int, default=0, help="doar primele N documente (test rapid)")
    ap.add_argument("--procese", type=int, default=8)
    args = ap.parse_args()

    from app.ingestion.manifest import read_manifest
    uris = [e.uri for e in read_manifest(DATA / "manifest.csv") if e.source_type == "pdf"]
    if args.limita:
        uris = uris[:args.limita]
    jobs = [(u, e) for u in uris for e in args.motoare]
    print(f"{len(uris)} documente × {len(args.motoare)} motoare = {len(jobs)} extrageri", flush=True)

    rows, t0 = [], time.perf_counter()
    with ProcessPoolExecutor(args.procese) as pool:
        futures = [pool.submit(masoara, u, e) for u, e in jobs]
        for i, f in enumerate(as_completed(futures), 1):
            rows.append(f.result())
            if i % 25 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)} ({time.perf_counter() - t0:.0f} s)", flush=True)

    rows.sort(key=lambda r: (r["uri"], args.motoare.index(r["motor"])))
    OUT.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with (OUT / "rezultate.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, delimiter=";")
        w.writeheader()
        w.writerows(rows)
    rezumat(rows, args.motoare)
    print(f"\nrezultate: {OUT / 'rezultate.csv'}")


if __name__ == "__main__":
    main()

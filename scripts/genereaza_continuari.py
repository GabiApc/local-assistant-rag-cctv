"""Întrebări de continuare (conversație de două replici) pentru evaluarea răspunsurilor (notebook-ul 04).

O continuare nu mai conține codul modelului: „Și cât consumă?”, „Câte camere pot conecta la el?”. Aplicația
trebuie să ia modelul din întrebarea anterioară (rag.search_query / rag.context_codes). Prima replică e o
întrebare cu cod de model (de obicei din setul principal); răspunsul asistentului la ea e generat la evaluare,
cu aceeași configurație, ca într-o conversație reală. La c10-c12 (motiv „model propus de asistent”) prima
replică nu are cod: modelul apare doar în răspunsul asistentului („cel recomandat de tine”).

Fișierul: data/evaluare/intrebari_continuare.csv, aceleași coloane ca setul principal plus `istoric`
(prima întrebare a utilizatorului). Răspunsul de referință = rândul întreg din tabelul fișei, căutat după
etichetă. Revizuit de om ca setul principal (verificat / observatii); nu se suprascrie fără --force.

Rulare: python scripts/genereaza_continuari.py [--force]
"""
import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import variante_bucati as vb  # noqa: E402

OUT = ROOT / "data" / "evaluare" / "intrebari_continuare.csv"
SEP = " || "

# (categorie, prima întrebare, fișa, continuarea, etichetele din tabel care răspund)
CONTINUARI = [
    ("camere", "Ce port de rețea are camera IPC-HF5541E-E?", "pdfs/camere/IPC-HF5541E-E_fisa_tehnica.pdf",
     "Și cât consumă?", ["Power Consumption"]),
    ("camere", "Cât cântărește camera IPC-HFW3849T1-AS-PV-PRO?", "pdfs/camere/IPC-HFW3849T1-AS-PV-PRO_fisa_tehnica.pdf",
     "La ce temperaturi poate funcționa?", ["Operating Temperature"]),
    ("camere", "Care este rezoluția maximă a camerei IPC-HDW1439V-A-IL?", "pdfs/camere/IPC-HDW1439V-A-IL_fisa_tehnica.pdf",
     "Cum se alimentează camera asta?", ["Power Supply"]),
    ("nvr", "Câte camere pot fi conectate la NVR-ul NVR4216-16P-4KS3?", "pdfs/nvr/NVR4216-16P-4KS3_fisa_tehnica.pdf",
     "Și câte hard diskuri suportă?", ["Disk Interface"]),
    ("nvr", "Câte porturi USB are NVR-ul NVR1104HS-W-S2-CE?", "pdfs/nvr/NVR1104HS-W-S2-CE_fisa_tehnica.pdf",
     "Câte camere pot conecta la el?", ["Access Channel"]),
    ("nvr", "Ce consum are NVR4208-EI?", "pdfs/nvr/NVR4208-EI_fisa_tehnica.pdf",      # cazul găsit în aplicație
     "câte camere pot conecta la el și cât spațiu de stocare suportă?", ["Access Channel", "HDD Interface"]),
    ("switch", "Cât consumă switch-ul LR2110-8ET-120?", None,
     "Dar la ce temperaturi funcționează?", ["Operating Temperature"]),
    ("interfoane", "Ce port de rețea are VTO2101E-P?", None,
     "Cum se alimentează?", ["Power Supply"]),
]
# modelul din prima întrebare nu e în documente: continuarea trebuie refuzată
FARA_RASPUNS = [("camere", "Ce rezoluție are camera Hikvision DS-2CD2143G2-I?", "Și cât consumă?", "model absent")]
# Prima întrebare nu are cod de model: asistentul propune un model, iar continuarea se referă la „cel recomandat”
# (cazul găsit în aplicație pe 2026-12-06: „ce cameră pentru ANPR?” -> „cel recomandat de tine ce caracteristici are?”).
# Aplicația trebuie să ia modelul din răspunsul asistentului (rag.history_context). Alegem nevoi pentru care corpusul
# are o singură fișă potrivită, ca răspunsul de referință să nu depindă de ce model alege LLM-ul:
# ITC413 e singura cameră ANPR, IPC-EBW5641-AS singura fisheye. c12 verifică și filtrul după tip cu negație
# („camera, nu NVR-ul”), după un răspuns care poate pomeni și un NVR.
RECOMANDATE = [
    ("camere", "Ce cameră pot folosi pentru citirea numerelor de înmatriculare?",
     "pdfs/camere/ITC413-PW4D-IZ1_fisa_tehnica.pdf",
     "Ce grad de protecție are camera pe care mi-ai recomandat-o?", ["Protection"]),
    ("camere", "Am nevoie de o cameră fisheye pentru un hol mare. Ce model ai?",
     "pdfs/camere/IPC-EBW5641-AS_fisa_tehnica.pdf",
     "Cât consumă cea recomandată?", ["Power Consumption"]),
    ("camere", "Ce cameră și ce NVR pot folosi pentru citirea numerelor de înmatriculare?",
     "pdfs/camere/ITC413-PW4D-IZ1_fisa_tehnica.pdf",
     "Și camera, nu NVR-ul, la ce temperaturi funcționează?", ["Operating Temperature"]),
]
MOTIV_RECOMANDAT = "model propus de asistent"


def fisa_dupa_cod(corpus: dict, intrebare: str) -> str:
    """Fișa al cărei cod de model apare în întrebare (cel mai lung cod, ca NVR4208-EI să nu bată NVR4208-EI2)."""
    potrivite = [u for u, d in corpus.items() if vb.cod_model(d["title"]).lower() in intrebare.lower()]
    return max(potrivite, key=lambda u: len(vb.cod_model(corpus[u]["title"])))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--force", action="store_true")
    if OUT.exists() and not p.parse_args().force:
        raise SystemExit(f"{OUT.relative_to(ROOT)} există deja (poate fi revizuit). Folosește --force pentru o ciornă nouă.")
    corpus = vb.incarca_corpus()
    rows = []

    def continuare(cat, istoric, uri, intrebare, etichete, motiv=""):
        uri = uri or fisa_dupa_cod(corpus, istoric)
        randuri = {e: line.strip() for e, _, line in vb.randuri_tabel(corpus[uri]["pages"])}
        lipsa = [e for e in etichete if e not in randuri]
        if lipsa:
            raise SystemExit(f"{uri}: lipsesc etichetele {lipsa}")
        rows.append({"id": f"c{len(rows) + 1:02d}", "tip": "continuare", "categorie": cat, "istoric": istoric,
                     "intrebare": intrebare, "fise": uri, "raspuns": SEP.join(randuri[e] for e in etichete),
                     "motiv": motiv, "verificat": "", "observatii": ""})

    for c in CONTINUARI:
        continuare(*c)
    for cat, istoric, intrebare, motiv in FARA_RASPUNS:
        rows.append({"id": f"c{len(rows) + 1:02d}", "tip": "fara_raspuns", "categorie": cat, "istoric": istoric,
                     "intrebare": intrebare, "fise": "", "raspuns": "", "motiv": motiv, "verificat": "", "observatii": ""})
    # după cele de mai sus, ca id-urile c01-c09 (citate în notebook-ul 04) să nu se schimbe
    for c in RECOMANDATE:
        continuare(*c, motiv=MOTIV_RECOMANDAT)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter=";")
        w.writeheader()
        w.writerows(rows)
    print(f"scris {OUT.relative_to(ROOT)}: {len(rows)} continuări")


if __name__ == "__main__":
    main()

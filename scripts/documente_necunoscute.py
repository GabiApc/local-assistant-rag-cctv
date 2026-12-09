"""Recunoaște clasificatorul un document care nu seamănă cu nimic din ce a învățat?

Problema: Logistic Regression alege mereu una dintre cele 4 categorii, pentru că softmax-ul n-are varianta „altceva”. La
„Adaugă document”, example.com a primit „camere” cu probabilitate 0,99. Vrem ca aplicația să spună „nu recunosc
documentul” când textul nu seamănă cu fișele pe care a învățat modelul.

Semnalele comparate, pentru fiecare chunk a documentului (vectori bge-m3 de lungime 1, ca la clasificator):
  probabilitate   probabilitatea categoriei câștigătoare (ce dă modelul de acum)
  centru          cosinusul cu cel mai apropiat centru de categorie (media vectorilor chunk-urilor ei)
  vecin           cosinusul cu cel mai apropiat chunk de training (1-NN)
Scorul documentului = mediana pe chunk-urile lui.

Pragul se alege DOAR din fișele cunoscute, cu validare pe familii (GroupKFold 5, ca în clasificator.py): fiecare fișă
e comparată doar cu chunk-urile familiilor din training-ul rundei ei, deci e „nouă”. Pragul lasă să treacă 99% din ele.
Apoi îl aplicăm pe documentele din data/evaluare/documente_necunoscute.csv: fișe de camere din familii pe care corpusul
nu le are (HDCVI, PTZ: trebuie recunoscute), fișe Dahua din alte categorii (alarme, control acces, monitoare,
accesorii) și pagini fără legătură (trebuie respinse). Documentele noi sunt comparate cu TOATE chunk-urile, ca în aplicație.

Rulare (rădăcina proiectului, venv, Ollama pornit):  python scripts/documente_necunoscute.py
Prima rulare descarcă documentele (data/raw/necunoscute/ pentru PDF-uri, data/raw/web/ pentru pagini).
Rezultat: reports/clasificator/necunoscute.csv și necunoscute.json; pentru aplicație: models/clasificator_necunoscut.json
(semnalul ales și pragul) și, dacă semnalul e „vecin”, models/clasificator_referinte.npy (vectorii chunk-urilor de training).
Se rulează din nou după scripts/clasificator.py, când se schimbă chunk-urile.
"""
import csv
import json
import sys
import time
import urllib.parse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "scripts"))

import clasificator as cl  # noqa: E402
import variante_bucati as vb  # noqa: E402
from app.config import settings  # noqa: E402
from app.ingestion import boilerplate  # noqa: E402
from app.ingestion.add_url import fetch_pdf  # noqa: E402
from app.ingestion.chunking import make_chunks  # noqa: E402
from app.ingestion.clean import clean_pages  # noqa: E402
from app.ingestion.extract import extract_pdf_cached, extract_web, web_snapshot_path  # noqa: E402

DATA = ROOT / "data"
LISTA = DATA / "evaluare" / "documente_necunoscute.csv"
PDF_DIR = DATA / "raw" / "necunoscute"
OUT = ROOT / "reports" / "clasificator"
MODEL_PRAG = ROOT / "models" / "clasificator_necunoscut.json"
MODEL_REF = ROOT / "models" / "clasificator_referinte.npy"
SEMNALE = ("probabilitate", "centru", "vecin")
CUANTILA = 0.01               # pragul lasă să treacă 99% din fișele cunoscute
ALES = "vecin"                # semnalul folosit în aplicație (vezi tabelul din main și notebook-ul 05, secțiunea 6.1)
PAUZA = 1.0


# ---------------------------------------------------------------- documentele de test

def incarca_lista() -> list[dict]:
    with LISTA.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, delimiter=";"))


def pagini(r: dict) -> list:
    """Paginile curățate ale unui document din listă, ca în POST /api/documents/suggest-category: PDF (descărcat o dată
    în data/raw/necunoscute/) sau pagină web (copia din data/raw/web/)."""
    pdf = PDF_DIR / f"{r['id']}.pdf"
    if not pdf.exists() and not web_snapshot_path(r["url"], DATA).exists():
        got = fetch_pdf(urllib.parse.quote(r["url"], safe=":/%?=&"))
        time.sleep(PAUZA)
        if got is not None:
            PDF_DIR.mkdir(parents=True, exist_ok=True)
            pdf.write_bytes(got[0])
    if pdf.exists():
        return clean_pages(extract_pdf_cached(pdf, DATA, settings.pdf_engine).pages)
    return clean_pages(extract_web(r["url"], DATA).pages)


def bucati_document(r: dict) -> list[str]:
    """Textele chunk-urilor, fără context: aceeași extragere, curățare, paragrafe repetate și împărțire ca la sugestie."""
    p, _ = boilerplate.strip(pagini(r), "", boilerplate.load(DATA / "boilerplate.json"))
    return [c.text for c in make_chunks(p)]


# ---------------------------------------------------------------- semnalele

class Referinta:
    """Ce știe detectorul despre datele de training: vectorii chunk-urilor, centrele categoriilor, clasificatorul."""

    def __init__(self, E: np.ndarray, y: np.ndarray):
        self.E = E
        c = np.stack([E[y == k].mean(0) for k in cl.CATEGORII])
        self.centre = c / np.linalg.norm(c, axis=1, keepdims=True)
        self.clf = LogisticRegression(C=100, max_iter=3000, class_weight="balanced").fit(E, y)

    def pe_bucati(self, V: np.ndarray) -> dict[str, np.ndarray]:
        """Cele trei semnale pentru fiecare chunk (V: vectorii chunk-urilor, de lungime 1)."""
        return {"probabilitate": self.clf.predict_proba(V).max(1), "centru": (V @ self.centre.T).max(1),
                "vecin": (V @ self.E.T).max(1)}

    def document(self, V: np.ndarray) -> dict:
        s = {k: float(np.median(v)) for k, v in self.pe_bucati(V).items()}
        voturi = pd.Series(self.clf.predict(V)).value_counts()
        return {**s, "categorie prezisă": voturi.index[0], "bucăți": len(V)}


def fise_cunoscute(D: pd.DataFrame, E: np.ndarray) -> pd.DataFrame:
    """Scorurile celor 202 fișe, fiecare comparată doar cu familiile de training din runda ei (GroupKFold 5)."""
    y, g, uri = D["categorie"].to_numpy(), D["familie"].to_numpy(), D["uri"].to_numpy()
    rows = []
    for tr, te in GroupKFold(cl.N_EXT).split(E, y, g):
        ref = Referinta(E[tr], y[tr])
        for u in pd.unique(uri[te]):
            idx = te[uri[te] == u]
            rows.append({"id": u, "grup": "fișă din corpus (familie nevăzută)", "asteptat": "recunoscut",
                         "categorie": y[idx[0]], "titlu": Path(u).stem, **ref.document(E[idx])})
    return pd.DataFrame(rows)


def praguri(K: pd.DataFrame) -> dict[str, float]:
    return {s: float(np.quantile(K[s], CUANTILA)) for s in SEMNALE}


def rezumat(T: pd.DataFrame, prag: dict) -> pd.DataFrame:
    """Pe grup și semnal: ce parte din documente trec de prag (= sunt recunoscute)."""
    out = pd.DataFrame({s: T.groupby("grup", sort=False)[s].apply(lambda v, s=s: float((v >= prag[s]).mean()))
                        for s in SEMNALE})
    out.insert(0, "documente", T.groupby("grup", sort=False).size())
    return out


def auc(T: pd.DataFrame) -> dict[str, float]:
    """Cât de bine desparte fiecare semnal fișele cunoscute de documentele care trebuie respinse (1 = perfect)."""
    sel = T[T["asteptat"].isin(["recunoscut", "necunoscut"]) & (T["grup"] != "fișă, categorie cunoscută")]
    return {s: float(roc_auc_score(sel["asteptat"] == "recunoscut", sel[s])) for s in SEMNALE}


# ---------------------------------------------------------------- rulare

def main():
    import warnings
    warnings.filterwarnings("ignore")
    pd.set_option("display.width", 250, "display.max_columns", 20)
    corpus, emb = vb.incarca_corpus(), vb.Embedder()
    D = cl.date_bucati(corpus)
    E = emb(list(D["text"]))
    K = fise_cunoscute(D, E)
    prag = praguri(K)

    ref = Referinta(E, D["categorie"].to_numpy())             # documentele noi: comparate cu toate chunk-urile
    rows = []
    for r in incarca_lista():
        texte = bucati_document(r)
        rows.append({k: r[k] for k in ("id", "grup", "asteptat", "categorie", "titlu")} | ref.document(emb(texte)))
        print(f"{r['id']} {r['titlu'][:40]:40s} {len(texte):3d} bucăți", flush=True)
    N = pd.DataFrame(rows)
    T = pd.concat([K, N], ignore_index=True)
    for s in SEMNALE:
        T[f"recunoscut ({s})"] = T[s] >= prag[s]

    print("\npraguri (99% din fișele cunoscute trec):", {s: round(v, 3) for s, v in prag.items()})
    R = rezumat(T, prag)
    print("\nce parte din fiecare grup e RECUNOSCUTĂ:\n" + R.round(3).to_string())
    A = auc(T)
    print("\nAUC fișe cunoscute vs. documente de respins:", {s: round(v, 3) for s, v in A.items()})
    print("\n" + N[["id", "grup", "titlu", "bucăți", *SEMNALE, "categorie prezisă"]].round(3).to_string(index=False))

    OUT.mkdir(parents=True, exist_ok=True)
    T.to_csv(OUT / "necunoscute.csv", index=False)
    (OUT / "necunoscute.json").write_text(json.dumps({
        "generat": pd.Timestamp.now().isoformat(timespec="seconds"), "semnal_ales": ALES, "cuantila": CUANTILA,
        "praguri": prag, "auc": A, "fise_cunoscute": len(K),
        "rezumat": [{"grup": g, **{k: (int(v) if k == "documente" else float(v)) for k, v in r.items()}}
                    for g, r in R.iterrows()],
        "documente": N.round(4).to_dict("records"),
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    exporta_pentru_aplicatie(E, prag, A)


def exporta_pentru_aplicatie(E: np.ndarray, prag: dict, A: dict) -> None:
    """Pragul semnalului ales (și, pentru „vecin”, vectorii chunk-urilor de training, float16) pentru backend/app/classifier.py."""
    MODEL_PRAG.parent.mkdir(parents=True, exist_ok=True)
    if ALES == "vecin":
        np.save(MODEL_REF, E.astype(np.float16))
    MODEL_PRAG.write_text(json.dumps({
        "descriere": "documente necunoscute (scripts/documente_necunoscute.py): scorul = mediana pe bucăți a "
                     f"semnalului „{ALES}”; sub prag, documentul nu seamănă cu fișele de antrenare",
        "semnal": ALES, "prag": round(prag[ALES], 4), "cuantila": CUANTILA, "auc": round(A[ALES], 4),
        "embedding_model": "bge-m3", "referinte": MODEL_REF.name if ALES == "vecin" else None, "bucati": len(E),
    }, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()

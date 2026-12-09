"""Evaluarea căutării pe setul de întrebări de test (criteriile „Modele”, „Evaluare” și „Comparație”).

Setul: data/evaluare/intrebari_test.csv (ciornă din scripts/genereaza_intrebari_test.py, revizuită de om).
Corpusul: cele 202 fișe (corpus_curatat.json) + paginile web din manifest (dicționarul de termeni), ca în aplicație.
Un chunk e RELEVANTĂ pentru o întrebare dacă vine dintr-o fișă acceptată (coloana fise; "*" = oricare)
și conține cel puțin un fragment din coloana raspuns (rândul întreg din tabel, comparat fără diferențe
de spații și de litere mari/mici). Un fragment scris „<fișă> :: <text>” e o sursă în plus, acceptată doar din
fișa aceea: un paragraf comun (boilerplate.py) rămâne întreg într-o singură fișă, iar în celelalte doar titlul
(q085: paragraful DMSS din fișa NVR4104-P-XXI e păstrat în fișa NVR4108-4116HS-8P-4KS2).

Căutăm ca aplicația (backend/app/retrieval.py), dar în memorie, pe chunk-urile produse de chunking.py:
  bm25    rank_bm25 pe "context text", cu tokenize() din aplicație; doar scorurile > 0
  dense   bge-m3 pe "context\\ntext" (ca la ingestie), cosinus
  hibrid  RRF între primele 30 din fiecare listă, apoi cel mult max_per_fisa chunks din aceeași fișă;
          w_bm25 = greutatea listei BM25 în RRF (aplicația: 1, la fel ca lista dense)
Așa putem încerca variante (max_words, limita pe fișă, parametrii BM25) fără să refacem ingestia.
Al doilea set, independent: cele 1.000 de întrebări automate din notebook-ul 02 („NVR4208-EI Power
Consumption”, în engleză, cu eticheta exactă din tabel): verificăm că o schimbare bună pentru întrebările
în română nu strică căutarea după termeni exacți.

Metrici, pe întrebările cu răspuns:
  Hit@1, Hit@5    chunk-ul relevant e pe primul loc / între primele 5 (5 = rag_k: câte intră în prompt)
  MRR@10          media lui 1/loc (0 dacă nu e în primele 10)
  în 1500 tokeni  răspunsul apare înainte să adunăm 1.500 de tokeni de chunks (comparație cinstită
                  între chunks mici și mari: 5 chunks mari aduc mai mult text decât 5 mici)
  acoperire@5     ce parte din fragmentele cerute apar în primele 5 (contează la grupe: 2 rânduri)
  fișa corectă @1 primul chunk e din fișa cerută (fără întrebările de tehnologie, la care merge orice fișă)
Refuzul (întrebările fără răspuns): două semnale fără LLM, cel mai mare cosinus (cât de „aproape” e cel
mai bun chunk) și regula „codul de model din întrebare nu apare nicăieri în corpus”.

Rulare (rădăcina proiectului, venv, Ollama pornit):  python scripts/evaluare_cautare.py
Rezultat: reports/cautare/{rezultate,refuz}.csv
"""
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "scripts"))

import variante_bucati as vb  # noqa: E402
from app.config import settings  # noqa: E402
from app.rag import model_codes  # noqa: E402
from app.ingestion.chunking import make_chunks  # noqa: E402
from app.retrieval import RRF_K, tokenize  # noqa: E402

INTREBARI = ROOT / "data" / "evaluare" / "intrebari_test.csv"
OUT = ROOT / "reports" / "cautare"
SEP = " || "
FISA_SEP = " :: "   # „<fișă> :: <fragment>”: sursă acceptată doar din fișa aceea
K = settings.rag_k                    # 5 chunks în prompt
CANDIDATI = settings.rag_candidates   # 30
MAX_PER_FISA = settings.rag_max_per_doc   # 0 = fără limită (era 3 înainte de notebook-ul 03)
BUGET = 1500
METODE = ("bm25", "dense", "hibrid")
METRICI = ["Hit@1", "Hit@5", "MRR@10", f"în {BUGET} tokeni", "acoperire@5", "fișa corectă @1"]


# ---------------------------------------------------------------- setul de întrebări

def incarca_intrebari(path: Path = INTREBARI, fara_respinse: bool = True) -> list[dict]:
    """Rândurile CSV-ului, cu fise și raspuns despărțite în liste. verificat = "nu" -> scoasă."""
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f, delimiter=";"))
    out = []
    for r in rows:
        if fara_respinse and r.get("verificat", "").strip().lower() == "nu":
            continue
        fragmente = [x for x in r["raspuns"].split(SEP) if x.strip()]
        out.append({**r, "fise": [x for x in r["fise"].split(SEP) if x.strip()],
                    "fragmente": [vb.norm(x) for x in fragmente if FISA_SEP not in x],
                    "alte_surse": [(u.strip(), vb.norm(f)) for u, f in (x.split(FISA_SEP, 1) for x in fragmente
                                                                        if FISA_SEP in x)],
                    "are_raspuns": r["tip"] != "fara_raspuns"})
    return out


def intrebari_automate(corpus: dict) -> list[dict]:
    """Cele 1.000 de întrebări automate din notebook-ul 02, în același format ca test set-ul."""
    return [{"id": f"a{i:04d}", "tip": "automata", "categorie": a["categorie"], "intrebare": a["intrebare"],
             "fise": [a["uri"]], "fragmente": [vb.norm(a["valoare"])], "motiv": "", "verificat": "",
             "are_raspuns": True} for i, a in enumerate(vb.genereaza_intrebari(corpus))]


def documente_web(corpus: dict) -> dict:
    """Paginile web din manifest care nu sunt în corpus_curatat.json (acolo sunt doar cele 202 fișe, salvate de
    notebook-ul 01), pregătite ca la ingestie: copia din data/raw/web/ -> curățare -> paragrafe repetate.
    Același format ca în corpus: {uri: {title, vendor, category, source_type, pages}}."""
    from app.ingestion import boilerplate
    from app.ingestion.clean import clean_pages
    from app.ingestion.extract import extract_cached
    from app.ingestion.manifest import default_title, read_manifest
    data, out = ROOT / "data", {}
    tabel = boilerplate.load(data / "boilerplate.json")
    for e in read_manifest(data / "manifest.csv"):
        if e.source_type == "web" and e.uri not in corpus:
            ex = extract_cached("web", e.uri, data)
            pages, _ = boilerplate.strip(clean_pages(ex.pages), e.uri, tabel)
            out[e.uri] = {"title": e.title or ex.title or default_title(e.uri), "vendor": e.vendor,
                          "category": e.category, "source_type": "web", "pages": pages}
    return out


def incarca_corpus_complet() -> tuple[dict, dict]:
    """(corpusul aplicației = fișe + pagini web, doar fișele). Întrebările automate se fac din fișe."""
    fise = vb.incarca_corpus()
    return {**fise, **documente_web(fise)}, fise


# ---------------------------------------------------------------- căutarea

class Cautare:
    """Indexul BM25 și vectorii bge-m3 pentru o listă de chunks (uri, context, Chunk)."""

    def __init__(self, ch: list, emb: "vb.Embedder", k1: float = 1.5, b: float = 0.75):
        from rank_bm25 import BM25Okapi
        self.ch, self.emb = ch, emb
        intrari = [f"{ctx}\n{c.text}" for _, ctx, c in ch]
        self.uris = [u for u, _, _ in ch]
        self.texte = [vb.norm(c.text) for _, _, c in ch]
        self.tokeni = np.array([vb.n_tokeni(x) for x in intrari])
        self.bm25 = BM25Okapi([tokenize(f"{ctx} {c.text}") for _, ctx, c in ch], k1=k1, b=b)
        self.vec = emb(intrari)

    def clasamente(self, intrebare: str, max_per_fisa: int = MAX_PER_FISA, w_bm25: float = 1.0,
                   qvec: np.ndarray | None = None) -> tuple[dict[str, list[int]], float]:
        """Indicii chunk-urilor, în ordine, pentru fiecare metodă; plus cel mai mare cosinus."""
        s_bm = self.bm25.get_scores(tokenize(intrebare))
        bm = [int(i) for i in np.argsort(-s_bm)[:CANDIDATI] if s_bm[i] > 0]
        qv = self.emb([intrebare])[0] if qvec is None else qvec
        sim = self.vec @ qv
        de = [int(i) for i in np.argsort(-sim)[:CANDIDATI]]
        puncte = defaultdict(float)
        for greutate, lista in ((1.0, de), (w_bm25, bm)):
            for loc, i in enumerate(lista):
                puncte[i] += greutate / (RRF_K + loc)
        luate, hi = defaultdict(int), []
        for i in sorted(puncte, key=lambda i: -puncte[i]):
            if max_per_fisa <= 0 or luate[self.uris[i]] < max_per_fisa:
                luate[self.uris[i]] += 1
                hi.append(i)
        return {"bm25": bm, "dense": de, "hibrid": hi}, float(sim.max())

    def relevanta(self, q: dict, i: int) -> bool:
        return ((q["fise"] == ["*"] or self.uris[i] in q["fise"]) and any(f in self.texte[i] for f in q["fragmente"])
                or any(self.uris[i] == u and f in self.texte[i] for u, f in q.get("alte_surse", [])))

    def relevante(self, q: dict) -> list[int]:
        return [i for i in range(len(self.ch)) if self.relevanta(q, i)]


def evalueaza(cautare: Cautare, intrebari: list[dict], max_per_fisa: int = MAX_PER_FISA,
              w_bm25: float = 1.0, buget: int = BUGET) -> pd.DataFrame:
    """Un rând pe întrebare × metodă. Întrebările fără răspuns au doar cos_max."""
    qvec = cautare.emb([q["intrebare"] for q in intrebari])
    rows = []
    for qi, q in enumerate(intrebari):
        liste, cos_max = cautare.clasamente(q["intrebare"], max_per_fisa, w_bm25, qvec[qi])
        for metoda, lista in liste.items():
            r = {"id": q["id"], "tip": q["tip"], "categorie": q["categorie"], "metodă": metoda,
                 "cos_max": cos_max, "top1": lista[0] if lista else None}
            if q["are_raspuns"]:
                loc = next((p for p, i in enumerate(lista[:10], 1) if cautare.relevanta(q, i)), None)
                cheltuit, in_buget = 0, False
                for i in lista:
                    cheltuit += cautare.tokeni[i]
                    if cheltuit > buget:
                        break
                    if cautare.relevanta(q, i):
                        in_buget = True
                        break
                gasite = {f for i in lista[:K] for f in q["fragmente"]
                          if (q["fise"] == ["*"] or cautare.uris[i] in q["fise"]) and f in cautare.texte[i]}
                r.update({"loc": loc, "Hit@1": loc == 1, "Hit@5": bool(loc and loc <= 5),
                          "MRR@10": 1 / loc if loc else 0.0, f"în {buget} tokeni": in_buget,
                          "acoperire@5": len(gasite) / len(q["fragmente"]),
                          "fișa corectă @1": (bool(lista) and cautare.uris[lista[0]] in q["fise"])
                          if q["fise"] != ["*"] else np.nan})
            rows.append(r)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- statistică

def interval(x, n: int = 5000, seed: int = 0) -> tuple[float, float, float]:
    """Media și intervalul de încredere 95% (bootstrap: tragem întrebările cu întoarcere)."""
    x = np.asarray(x, dtype=float)
    boot = x[np.random.default_rng(seed).integers(0, len(x), size=(n, len(x)))].mean(axis=1)
    return x.mean(), *np.percentile(boot, [2.5, 97.5])


def diferenta(a, b, n: int = 5000, seed: int = 0) -> tuple[float, float, float]:
    """Diferența b - a pe ACELEAȘI întrebări, cu interval 95% (bootstrap pe perechi)."""
    return interval(np.asarray(b, dtype=float) - np.asarray(a, dtype=float), n, seed)


def tabel(R: pd.DataFrame, dupa: list[str], metrici: list[str] = METRICI) -> pd.DataFrame:
    """Media fiecărei metrici, cu intervalul 95% scris „0,72 [0,61; 0,83]”."""
    def fmt(x):
        x = x.dropna()
        if x.empty:
            return "-"
        m, lo, hi = interval(x)
        return f"{m:.2f} [{lo:.2f}; {hi:.2f}]"
    return R.dropna(subset=["MRR@10"]).groupby(dupa, sort=False)[metrici].agg(fmt)


def pereche(R: pd.DataFrame, a: dict, b: dict, metrica: str) -> tuple[float, float, float]:
    """diferenta() între două selecții din R (ex. {"metodă": "dense"} vs {"metodă": "hibrid"})."""
    sel = lambda f: R.loc[np.logical_and.reduce([R[k] == v for k, v in f.items()]) & R["MRR@10"].notna()] \
        .sort_values("id")[metrica].astype(float).to_numpy()
    return diferenta(sel(a), sel(b))


# ---------------------------------------------------------------- refuzul, fără LLM

def text_corpus(corpus: dict) -> str:
    return vb.norm(" ".join(d["title"] + " " + " ".join(t for _, t in d["pages"]) for d in corpus.values()))


def coduri_absente(intrebare: str, text: str) -> list[str]:
    """Codurile de model din întrebare (rag.model_codes, ca în aplicație) care nu apar nicăieri în corpus.
    Prefixul DH-/DHI- nu contează: fișele scriu de multe ori codul fără el. (Aplicația face aceeași
    verificare în baza de date: retrieval.unknown_codes.)"""
    return [c for c in model_codes(intrebare) if vb.norm(re.sub(r"^DHI?-", "", c)) not in text]


def matrice(adevar, prezis) -> pd.DataFrame:
    """Confusion matrix pentru clasa „refuz” (True = întrebarea nu are răspuns în documente)."""
    adevar, prezis = np.asarray(adevar, bool), np.asarray(prezis, bool)
    return pd.DataFrame([[np.sum(adevar & prezis), np.sum(adevar & ~prezis)],
                         [np.sum(~adevar & prezis), np.sum(~adevar & ~prezis)]],
                        index=["adevăr: fără răspuns", "adevăr: cu răspuns"],
                        columns=["prezis: refuz", "prezis: caută"])


def prf(adevar, prezis) -> dict:
    adevar, prezis = np.asarray(adevar, bool), np.asarray(prezis, bool)
    tp, fp, fn = np.sum(adevar & prezis), np.sum(~adevar & prezis), np.sum(adevar & ~prezis)
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"precizie": p, "recall": r, "F1": 2 * p * r / (p + r) if p + r else 0.0,
            "acuratețe": np.mean(adevar == prezis)}


def prag_lasa_unul_afara(scor, adevar) -> np.ndarray:
    """Pragul de cosinus sub care refuzăm, ales FĂRĂ întrebarea pe care o clasificăm.

    Pentru fiecare întrebare: pe celelalte, alegem pragul cu cel mai mare F1 (pragurile încercate sunt
    mijloacele dintre scoruri vecine), apoi îl aplicăm întrebării lăsate deoparte. Așa rezultatul nu
    e umflat de faptul că pragul a „văzut” întrebarea."""
    scor, adevar = np.asarray(scor, float), np.asarray(adevar, bool)
    prezis = np.zeros(len(scor), bool)
    for i in range(len(scor)):
        m = np.arange(len(scor)) != i
        s = np.sort(scor[m])
        praguri = (s[1:] + s[:-1]) / 2
        f1 = [prf(adevar[m], scor[m] < t)["F1"] for t in praguri]
        prezis[i] = scor[i] < praguri[int(np.argmax(f1))]
    return prezis


# ---------------------------------------------------------------- rulare

# Configurația inițială a aplicației și cea propusă de notebook-ul 03 (secțiunea 5), aplicată în config.py
INITIAL = {"max_words": 250, "max_per_fisa": 3, "w_bm25": 1.0, "k1": 1.5, "b": 0.75}
PROPUS = {"max_words": 250, "max_per_fisa": settings.rag_max_per_doc, "w_bm25": settings.rag_bm25_weight,
          "k1": settings.bm25_k1, "b": settings.bm25_b}


class Banc:
    """Construiește (o singură dată) căutarea pentru fiecare max_words / k1 / b și evaluează configurații."""

    def __init__(self, corpus: dict, emb: "vb.Embedder"):
        self.corpus, self.emb, self._c = corpus, emb, {}

    def cautare(self, max_words: int = 250, k1: float = 1.5, b: float = 0.75) -> Cautare:
        if (max_words, k1, b) not in self._c:
            ch = (self._c[(max_words, 1.5, 0.75)].ch if (max_words, 1.5, 0.75) in self._c
                  else vb.bucati(self.corpus, lambda p: make_chunks(p, max_words=max_words)))
            self._c[(max_words, k1, b)] = Cautare(ch, self.emb, k1=k1, b=b)
        return self._c[(max_words, k1, b)]

    def evalueaza(self, intrebari: list[dict], cfg: dict) -> pd.DataFrame:
        c = self.cautare(cfg["max_words"], cfg["k1"], cfg["b"])
        return evalueaza(c, intrebari, cfg["max_per_fisa"], cfg["w_bm25"]).assign(**cfg)


def main():
    import warnings
    warnings.filterwarnings("ignore")
    (corpus, fise), emb = incarca_corpus_complet(), vb.Embedder()
    banc = Banc(corpus, emb)
    intrebari = incarca_intrebari()
    print(f"{len(intrebari)} întrebări ({sum(q['are_raspuns'] for q in intrebari)} cu răspuns), "
          f"verificate: {sum(q['verificat'].strip().lower() == 'da' for q in intrebari)}")
    seturi = {"test (RO)": intrebari, "automat (EN)": intrebari_automate(fise)}
    R = pd.concat([banc.evalueaza(qs, cfg).assign(set=nume, configurație=nc)
                   for nume, qs in seturi.items() for nc, cfg in (("inițial", INITIAL), ("propus", PROPUS))],
                  ignore_index=True)
    text = text_corpus(corpus)
    refuz = pd.DataFrame([{"id": q["id"], "tip": q["tip"], "motiv": q["motiv"], "intrebare": q["intrebare"],
                           "fara_raspuns": not q["are_raspuns"],
                           "cod_absent": bool(coduri_absente(q["intrebare"], text))} for q in intrebari])
    refuz = refuz.merge(R[(R.set == "test (RO)") & (R.configurație == "inițial") & (R.metodă == "dense")]
                        [["id", "cos_max"]], on="id")
    OUT.mkdir(parents=True, exist_ok=True)
    R.to_csv(OUT / "rezultate.csv", index=False)
    refuz.to_csv(OUT / "refuz.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 20)
    for nume in seturi:
        print(f"\n{nume}")
        print(tabel(R[R.set == nume], ["configurație", "metodă"], ["Hit@1", "Hit@5", "MRR@10"]).to_string())
    print("\nregula „cod de model absent”:")
    print(matrice(refuz.fara_raspuns, refuz.cod_absent).to_string())


if __name__ == "__main__":
    main()

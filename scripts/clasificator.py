"""Clasificatorul de categorie (criteriile „Modele”, „Evaluare” și „Comparație”).

Problema: dată un chunk de text sau o întrebare, în ce categorie de produs e: camere, interfoane, nvr, switch?
La ce folosește în aplicație: categoria prezisă pentru întrebare poate fi un filtru de metadate în căutare
(retrieval.search(category=...)), iar categoria prezisă pentru un document nou poate fi propusă la „Adaugă document”.

Datele de training: chunk-urile produse de chunking.py (aceleași ca în baza de date), cu eticheta = categoria fișei.
Folosim DOAR textul chunk-ului, fără contextul „Titlu (Producător) · Secțiune”: titlul e codul de model (IPC-…, NVR…),
care ar da categoria „gratis” și ar face comparația dintre modele fără sens.

Împărțirea: GroupKFold pe FAMILII de produse (NVR5432-EI2 și NVR5464-EI2 au fișe aproape identice: dacă una ar fi
la training și cealaltă la test, scorul ar fi umflat). Nested cross-validation: bucla exterioară (5 grupe) măsoară,
bucla interioară (GridSearchCV, 3 grupe) alege parametrii doar din datele de training ale fiecărei runde.

Modelele comparate:
  cea mai frecventă clasă      baseline (DummyClassifier)
  TF-IDF + Naive Bayes         MultinomialNB, alpha din grilă
  TF-IDF + LogReg              LogisticRegression, C din grilă
  TF-IDF + SVM                 LinearSVC, C din grilă
  bge-m3 + LogReg              embeddings multilingve (aceleași ca în căutare), LogisticRegression
TF-IDF: cuvinte (1-2 grame) sau secvențe de 3-5 caractere, ales tot de GridSearchCV.

Testul care contează pentru aplicație: întrebările în ROMÂNĂ din data/evaluare/intrebari_test.csv (modelele
au văzut doar text în engleză), în trei variante: întrebarea așa cum e, fără codul de model, fără cod și fără
cuvântul care spune tipul produsului („camera”, „NVR-ul”, „switch-ul”, „interfonul”).
Pe întrebări mai comparăm o bază FĂRĂ învățare automată (RegulaCod: prefixul codului de model → categoria) și
combinația „regula, altfel bge-m3”. Pe chunks regula nu se aplică: chunk-urile n-au codul de model.

Rulare (rădăcina proiectului, venv, Ollama pornit):  python scripts/clasificator.py
Rezultat: reports/clasificator/*.csv și rezultate.json; modelul ales, pentru aplicație: models/clasificator_categorie.json
"""
import hashlib
import json
import pickle
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "scripts"))

import evaluare_cautare as ec  # noqa: E402
import variante_bucati as vb  # noqa: E402
from app.ingestion.chunking import make_chunks  # noqa: E402
from app.retrieval import RRF_K, tokenize  # noqa: E402

OUT = ROOT / "reports" / "clasificator"
CACHE = ROOT / "data" / "cache" / "clasificator"
MODEL_APP = ROOT / "models" / "clasificator_categorie.json"
CATEGORII = ["camere", "interfoane", "nvr", "switch"]
N_EXT, N_INT = 5, 3


# ---------------------------------------------------------------- datele

def familie(title: str) -> str:
    """Familia de produs din codul de model: literele de la început + primele două cifre.
    'DH-IPC-HDBW2449E-S-IL' -> 'IPC-HDBW24', 'NVR5432-EI2' -> 'NVR54', 'KTP03' -> 'KTP03'."""
    cod = vb.cod_model(title).upper()
    m = re.match(r"([A-Z]+(?:-[A-Z]+)*)-?(\d{1,2})", cod)
    return m.group(1) + m.group(2) if m else cod


def date_bucati(corpus: dict) -> pd.DataFrame:
    """Un rând pe chunk: fișa, categoria (eticheta), familia (grupul pentru împărțire), textul."""
    return pd.DataFrame([{"uri": u, "categorie": corpus[u]["category"], "familie": familie(corpus[u]["title"]),
                          "sectiune": c.section, "text": c.text, "cuvinte": c.n_words, "pagina": c.page_start}
                         for u, _, c in vb.bucati(corpus, make_chunks)])


_COD = re.compile(r"[^\s?!,]*(?=[^\s?!,]*\d)(?=[^\s?!,]*[A-Z])[^\s?!,]*")         # un cuvânt cu cifre și majuscule: IPC-HF5541E-E, KTX03
_TIP = re.compile(r"\b(?:camer\w*|nvr\S*|switch\S*|interfon\w*|monitor\w*|kit\w*|dahua)\b", re.I)


def fara_cod(q: str) -> str:
    return re.sub(r"\s+([?,.])", r"\1", re.sub(r"\s{2,}", " ", _COD.sub("", q))).strip()


def fara_cod_si_tip(q: str) -> str:
    return fara_cod(_TIP.sub("", fara_cod(q)))


VARIANTE_INTREBARE = {"întrebarea întreagă": lambda q: q, "fără cod de model": fara_cod,
                      "fără cod și fără tipul produsului": fara_cod_si_tip}


def intrebari_cu_categorie() -> list[dict]:
    """Întrebările din test set care au o categorie (cu răspuns sau „model absent” / „lipsește din fișă”)."""
    return [q for q in ec.incarca_intrebari() if q["categorie"] in CATEGORII]


# ---------------------------------------------------------------- regula pe codul de model (bază fără ML)

REGULA = "regula pe cod (fără ML)"
COMBINAT = "regula, altfel bge-m3"
NU_STIE = "nu știe"
_TIPURI = [(re.compile(r"\bcamer", re.I), "camere"), (re.compile(r"\bnvr", re.I), "nvr"),
           (re.compile(r"\bswitch", re.I), "switch"), (re.compile(r"\b(?:interfon|monitor|kit\b)", re.I), "interfoane")]


def prefix_cod(cod: str) -> str | None:
    """Literele de la începutul unui cod de model, urmate de cratimă sau cifră; fără „DH-” / „DHI-”.
    'DH-IPC-HDBW2449E-S-IL' -> 'IPC', 'NVR5432-EI2' -> 'NVR', 'DHI-KTX03' -> 'KTX'; 'H.265', '4K' -> None."""
    m = re.match(r"([A-Z]+)(?=[-\d])", re.sub(r"^DHI?-", "", cod.upper()))
    return m.group(1) if m else None


class RegulaCod:
    """Baseline fără învățare automată, pentru întrebări: categoria din prefixul codului de model scris în
    întrebare (IPC → camere, NVR → nvr, PFS → switch, VTO → interfoane); dacă nu e niciun cod cunoscut, din cuvântul
    care spune tipul produsului („camera”, „NVR-ul”, „switch-ul”, „interfonul”). Dacă indiciile lipsesc sau se
    contrazic (două categorii), nu răspunde.

    Singurul lucru „învățat” e tabelul prefix → categorie, numărat din titlurile fișelor (titlul = codul de model):
    fiecare prefix primește categoria cea mai frecventă."""

    def __init__(self, titluri: list[str], categorii: list[str]):
        numar: dict[str, Counter] = defaultdict(Counter)
        for titlu, cat in zip(titluri, categorii):
            for cod in titlu.split(" / "):
                if p := prefix_cod(cod.strip()):
                    numar[p][cat] += 1
        self.prefixe = {p: n.most_common(1)[0][0] for p, n in sorted(numar.items())}

    def __call__(self, intrebare: str) -> tuple[str | None, str]:
        """(categoria sau None, de unde vine: „cod”, „tip” sau „-”)."""
        din_cod = {self.prefixe[p] for p in map(prefix_cod, _COD.findall(intrebare)) if p in self.prefixe}
        if din_cod:
            return (din_cod.pop(), "cod") if len(din_cod) == 1 else (None, "-")
        din_tip = {c for r, c in _TIPURI if r.search(intrebare)}
        return (din_tip.pop(), "tip") if len(din_tip) == 1 else (None, "-")


def regula_fara_familie(corpus: dict, q: dict) -> RegulaCod:
    """Regula cu tabelul de prefixe numărat din toate fișele, MAI PUȚIN familia fișei despre care e întrebarea:
    produsul întrebat e nevăzut, ca la cross-validation pe familii (KTX03 e singurul KTX, deci fără el prefixul KTX nu
    există). E mai strict decât la modelele ML, care au văzut la training chunk-urile fișei întrebate."""
    fam = {familie(corpus[u]["title"]) for u in q["fise"] if u in corpus}
    alese = [d for d in corpus.values() if familie(d["title"]) not in fam]
    return RegulaCod([d["title"] for d in alese], [d["category"] for d in alese])


def prezice_regula(corpus: dict, intrebari: list[dict], texte: list[str] | None = None) -> list[tuple[str | None, str]]:
    texte = texte or [q["intrebare"] for q in intrebari]
    return [regula_fara_familie(corpus, q)(t) for q, t in zip(intrebari, texte)]


# ---------------------------------------------------------------- modelele

def modele(emb: "vb.Embedder") -> dict:
    """Numele modelului -> (pipeline care primește texte, grila de parametri pentru GridSearchCV)."""
    def tfidf():
        return TfidfVectorizer(strip_accents="unicode", lowercase=True, sublinear_tf=True, min_df=2)

    analizoare = [{"tfidf__analyzer": ["word"], "tfidf__ngram_range": [(1, 2)]},
                  {"tfidf__analyzer": ["char_wb"], "tfidf__ngram_range": [(3, 5)]}]
    cu = lambda extra: [{**a, **extra} for a in analizoare]
    vectori = FunctionTransformer(lambda X: emb(list(X)))           # bge-m3, cu cache pe disc
    return {
        "cea mai frecventă clasă": (Pipeline([("clf", DummyClassifier(strategy="most_frequent"))]), {}),
        "TF-IDF + Naive Bayes": (Pipeline([("tfidf", tfidf()), ("clf", MultinomialNB())]),
                                 cu({"clf__alpha": [0.01, 0.1, 1.0]})),
        "TF-IDF + LogReg": (Pipeline([("tfidf", tfidf()),
                                      ("clf", LogisticRegression(max_iter=3000, class_weight="balanced"))]),
                            cu({"clf__C": [1.0, 10.0, 100.0]})),
        "TF-IDF + SVM": (Pipeline([("tfidf", tfidf()), ("clf", LinearSVC(class_weight="balanced"))]),
                         cu({"clf__C": [0.1, 1.0, 10.0]})),
        "bge-m3 + LogReg": (Pipeline([("emb", vectori),
                                      ("clf", LogisticRegression(max_iter=3000, class_weight="balanced"))]),
                            {"clf__C": [1.0, 10.0, 100.0]}),
    }


def _cauta(model, grila, X, y, g):
    gs = GridSearchCV(model, grila or [{}], cv=GroupKFold(N_INT), scoring="f1_macro", n_jobs=1)
    return gs.fit(X, y, groups=g)


def _parametri(p: dict) -> str:
    return ", ".join(f"{k.split('__')[-1]}={v}" for k, v in sorted(p.items())) or "-"


def validare(D: pd.DataFrame, emb: "vb.Embedder", cache: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Nested cross-validation pentru fiecare model (~4 minute; rezultatul se păstrează în data/cache/clasificator/,
    cu cheia = chunk-urile, etichetele, grupele și grilele: orice schimbare o refacere).
    Întoarce (rezumat pe model, predicțiile pe fiecare chunk din runda în care a fost la test)."""
    X, y, g = D["text"].to_numpy(object), D["categorie"].to_numpy(object), D["familie"].to_numpy(object)
    grile = {n: grila for n, (_, grila) in modele(emb).items()}
    cheie = hashlib.sha1(repr((list(X), list(y), list(g), grile, N_EXT, N_INT)).encode()).hexdigest()[:16]
    fisier = CACHE / f"validare_{cheie}.pkl"
    if cache and fisier.exists():
        return pickle.loads(fisier.read_bytes())
    emb(list(X))                                    # calculează o dată embeddings-urile lipsă
    rezumat, pred = [], pd.DataFrame({"uri": D["uri"], "categorie": y})
    for nume, (model, grila) in modele(emb).items():
        t0, p, scoruri, alesi = time.time(), np.empty(len(y), object), [], []
        for tr, te in GroupKFold(N_EXT).split(X, y, g):
            gs = _cauta(model, grila, X[tr], y[tr], g[tr])
            p[te] = gs.predict(X[te])
            scoruri.append((accuracy_score(y[te], p[te]), f1_score(y[te], p[te], average="macro")))
            alesi.append(_parametri(gs.best_params_))
        s = np.array(scoruri)
        rezumat.append({"model": nume, "acuratețe": s[:, 0].mean(), "F1 macro": s[:, 1].mean(),
                        "F1 macro (abatere)": s[:, 1].std(), "parametri aleși (cel mai des)":
                        Counter(alesi).most_common(1)[0][0], "secunde": time.time() - t0})
        pred[nume] = p
    out = pd.DataFrame(rezumat), pred
    CACHE.mkdir(parents=True, exist_ok=True)
    fisier.write_bytes(pickle.dumps(out))
    return out


def amestecat_vs_familii(D: pd.DataFrame) -> pd.DataFrame:
    """Același model (TF-IDF cuvinte + LogReg, C=10), două feluri de a împărți chunk-urile în 5 grupe:
    la întâmplare (chunks din aceeași fișă și din fișe-surori ajung și la training, și la test) și pe familii."""
    from sklearn.model_selection import KFold, cross_val_score
    X, y, g = D["text"].to_numpy(object), D["categorie"].to_numpy(object), D["familie"].to_numpy(object)
    m = Pipeline([("tfidf", TfidfVectorizer(strip_accents="unicode", sublinear_tf=True, min_df=2, ngram_range=(1, 2))),
                  ("clf", LogisticRegression(C=10, max_iter=3000, class_weight="balanced"))])
    return pd.DataFrame([{"împărțire": nume, "F1 macro": cross_val_score(m, X, y, groups=g, cv=cv,
                                                                         scoring="f1_macro").mean()}
                         for nume, cv in (("la întâmplare (KFold)", KFold(N_EXT, shuffle=True, random_state=0)),
                                          ("pe familii (GroupKFold)", GroupKFold(N_EXT)))])


def per_categorie(adevar, prezis) -> pd.DataFrame:
    p, r, f, n = precision_recall_fscore_support(adevar, prezis, labels=CATEGORII, zero_division=0)
    return pd.DataFrame({"precizie": p, "recall": r, "F1": f, "bucăți": n}, index=CATEGORII)


def matrice(adevar, prezis) -> pd.DataFrame:
    return pd.DataFrame(confusion_matrix(adevar, prezis, labels=CATEGORII),
                        index=[f"adevăr: {c}" for c in CATEGORII], columns=[f"prezis: {c}" for c in CATEGORII])


def pe_fise(pred: pd.DataFrame, nume: str) -> pd.Series:
    """Categoria unei fișe întregi = votul majoritar al chunk-urilor ei (toate chunk-urile unei fișe sunt la test
    în aceeași rundă, pentru că împărțim pe familii). Folosire: propunerea categoriei la „Adaugă document”."""
    vot = pred.groupby("uri")[nume].agg(lambda s: s.value_counts().index[0])
    return vot.eq(pred.groupby("uri")["categorie"].first())


def antreneaza_final(D: pd.DataFrame, emb: "vb.Embedder") -> dict:
    """Fiecare model, cu parametrii aleși de GridSearchCV (GroupKFold 5) pe TOATE chunk-urile."""
    X, y, g = D["text"].to_numpy(object), D["categorie"].to_numpy(object), D["familie"].to_numpy(object)
    out = {}
    for nume, (model, grila) in modele(emb).items():
        gs = GridSearchCV(model, grila or [{}], cv=GroupKFold(N_EXT), scoring="f1_macro", n_jobs=1).fit(X, y, groups=g)
        out[nume] = gs.best_estimator_
    return out


def test_intrebari(finale: dict, intrebari: list[dict], corpus: dict | None = None) -> pd.DataFrame:
    """Un rând pe întrebare × variantă × model: categoria prezisă și dacă e corectă.
    Cu corpus: și regula pe cod (NU_STIE când nu răspunde, numărat greșit) și combinația „regula, altfel bge-m3”."""
    rows = []
    for vn, f in VARIANTE_INTREBARE.items():
        texte = [f(q["intrebare"]) for q in intrebari]
        prezise = {nume: m.predict(np.array(texte, object)) for nume, m in finale.items()}
        if corpus is not None:
            reg = prezice_regula(corpus, intrebari, texte)
            prezise[REGULA] = [c or NU_STIE for c, _ in reg]
            prezise[COMBINAT] = [c or b for (c, _), b in zip(reg, prezise[ALES])]
        for nume, p in prezise.items():
            for q, t, x in zip(intrebari, texte, p):
                rows.append({"id": q["id"], "tip": q["tip"], "variantă": vn, "model": nume, "text": t,
                             "categorie": q["categorie"], "prezis": x, "corect": x == q["categorie"]})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- căutarea cu filtru pe categorie

def clasament(c: "ec.Cautare", intrebare: str, qvec: np.ndarray, permis: np.ndarray | None,
              w_bm25: float) -> list[int]:
    """Lista hibridă din Cautare.clasamente (fără limită pe fișă, ca în aplicație), restrânsă la chunk-urile
    permise, la fel ca retrieval.search(category=...): BM25 și dense caută doar în categoria cerută."""
    s_bm = c.bm25.get_scores(tokenize(intrebare))
    sim = c.vec @ qvec
    if permis is not None:
        s_bm, sim = np.where(permis, s_bm, 0.0), np.where(permis, sim, -np.inf)
    bm = [int(i) for i in np.argsort(-s_bm)[:ec.CANDIDATI] if s_bm[i] > 0]
    de = [int(i) for i in np.argsort(-sim)[:ec.CANDIDATI] if np.isfinite(sim[i])]
    puncte: dict[int, float] = {}
    for greutate, lista in ((1.0, de), (w_bm25, bm)):
        for loc, i in enumerate(lista):
            puncte[i] = puncte.get(i, 0.0) + greutate / (RRF_K + loc)
    return sorted(puncte, key=lambda i: -puncte[i])


def cautare_cu_filtru(c: "ec.Cautare", corpus: dict, intrebari: list[dict], filtre: dict[str, dict],
                      w_bm25: float) -> pd.DataFrame:
    """filtre: numele variantei -> {id întrebare: categorie sau None (fără filtru)}."""
    cat_bucata = np.array([corpus[u]["category"] for u in c.uris])
    qvec = c.emb([q["intrebare"] for q in intrebari])
    rows = []
    for nume, f in filtre.items():
        for qi, q in enumerate(intrebari):
            cat = f.get(q["id"])
            lista = clasament(c, q["intrebare"], qvec[qi], None if cat is None else cat_bucata == cat, w_bm25)
            loc = next((p for p, i in enumerate(lista[:10], 1) if c.relevanta(q, i)), None)
            rows.append({"id": q["id"], "tip": q["tip"], "variantă": nume, "filtru": cat or "-", "loc": loc,
                         "Hit@1": loc == 1, "Hit@5": bool(loc and loc <= 5), "MRR@10": 1 / loc if loc else 0.0})
    return pd.DataFrame(rows)


def praguri(model: Pipeline, intrebari: list[dict], valori=(0.0, 0.6, 0.7, 0.8, 0.9, 0.95)) -> pd.DataFrame:
    """Dacă folosim categoria doar când modelul e sigur (probabilitate ≥ prag): câte întrebări primesc o
    categorie (acoperire) și câte dintre acestea sunt corecte."""
    p = model.predict_proba(np.array([q["intrebare"] for q in intrebari], object))
    prezis, sigur = model.classes_[p.argmax(1)], p.max(1)
    ok = prezis == np.array([q["categorie"] for q in intrebari])
    return pd.DataFrame([{"prag": t, "acoperire": (sigur >= t).mean(),
                          "corecte din cele cu categorie": ok[sigur >= t].mean() if (sigur >= t).any() else np.nan,
                          "greșite folosite": int((~ok & (sigur >= t)).sum())} for t in valori])


def filtre_cautare(model: Pipeline, intrebari: list[dict], praguri_folosire=(0.7, 0.9),
                   corpus: dict | None = None) -> dict[str, dict]:
    """Variantele de filtru comparate în căutare: niciunul, categoria adevărată (cel mai bun caz posibil),
    categoria prezisă mereu, categoria prezisă doar peste un prag de încredere; cu corpus și „regula, altfel bge-m3”."""
    p = model.predict_proba(np.array([q["intrebare"] for q in intrebari], object))
    pc = {q["id"]: (model.classes_[r.argmax()], r.max()) for q, r in zip(intrebari, p)}
    f = {"fără filtru": {}, "categoria adevărată": {q["id"]: q["categorie"] or None for q in intrebari},
         "prezisă, mereu": {i: c for i, (c, _) in pc.items()}}
    for t in praguri_folosire:
        f[f"prezisă, încredere ≥ {t}"] = {i: (c if s >= t else None) for i, (c, s) in pc.items()}
    if corpus is not None:
        f[COMBINAT] = {q["id"]: c or pc[q["id"]][0] for q, (c, _) in zip(intrebari, prezice_regula(corpus, intrebari))}
    return f


# ---------------------------------------------------------------- training-ul: cum învață modelul

FRACTII = (0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0)


def modele_fixe(emb: "vb.Embedder") -> dict:
    """Cele două modele de urmărit la training, cu parametrii aleși de GridSearchCV (secțiunea 4 a notebook-ului)."""
    return {
        "bge-m3 + LogReg": Pipeline([("emb", FunctionTransformer(lambda X: emb(list(X)))),
                                     ("clf", LogisticRegression(C=100, max_iter=3000, class_weight="balanced"))]),
        "TF-IDF + LogReg": Pipeline([("tfidf", TfidfVectorizer(strip_accents="unicode", sublinear_tf=True, min_df=2,
                                                               analyzer="char_wb", ngram_range=(3, 5))),
                                     ("clf", LogisticRegression(C=10, max_iter=3000, class_weight="balanced"))]),
    }


def curba_invatare(D: pd.DataFrame, emb: "vb.Embedder", fractii=FRACTII, cache: bool = True) -> pd.DataFrame:
    """Learning curve: F1 macro pe training și pe validation, când modelul vede doar o parte din FAMILII.

    Pentru fiecare rundă GroupKFold (5) și fiecare fracție, alegem la întâmplare acea parte din familiile de training
    (sămânță fixă), antrenăm pe chunk-urile lor și măsurăm pe familiile de test, care rămân aceleași. Dacă validarea încă
    urcă la 100%, mai multe date ar ajuta; dacă s-a aplatizat, nu. Distanța dintre training și validare = cât învață
    pe de rost (overfitting)."""
    X, y, g = D["text"].to_numpy(object), D["categorie"].to_numpy(object), D["familie"].to_numpy(object)
    cheie = hashlib.sha1(repr((list(X), list(y), list(g), fractii, "v1")).encode()).hexdigest()[:16]
    fisier = CACHE / f"curba_{cheie}.pkl"
    if cache and fisier.exists():
        return pickle.loads(fisier.read_bytes())
    rng, rows = np.random.default_rng(0), []
    for runda, (tr, te) in enumerate(GroupKFold(N_EXT).split(X, y, g)):
        fam = np.unique(g[tr])
        ordine = rng.permutation(fam)
        for f in fractii:
            alese = set(ordine[:max(4, int(round(f * len(fam))))])
            sub = tr[np.isin(g[tr], list(alese))]
            if len(set(y[sub])) < len(CATEGORII):       # o categorie lipsă: adăugăm o familie din ea
                for c in set(CATEGORII) - set(y[sub]):
                    alese.add(next(x for x in ordine if x not in alese and c in set(y[tr][g[tr] == x])))
                sub = tr[np.isin(g[tr], list(alese))]
            for nume, m in modele_fixe(emb).items():
                m.fit(X[sub], y[sub])
                rows.append({"model": nume, "runda": runda, "fracție": f, "familii": len(alese), "bucăți": len(sub),
                             "antrenare": f1_score(y[sub], m.predict(X[sub]), average="macro"),
                             "validare": f1_score(y[te], m.predict(X[te]), average="macro")})
    out = pd.DataFrame(rows)
    CACHE.mkdir(parents=True, exist_ok=True)
    fisier.write_bytes(pickle.dumps(out))
    return out


def curba_loss(D: pd.DataFrame, emb: "vb.Embedder",
               iteratii=(1, 2, 3, 5, 8, 12, 20, 30, 50, 80, 120, 200, 300, 500)) -> pd.DataFrame:
    """Loss-ul (log loss) pe parcursul training-ului LogReg pe bge-m3, pe prima rundă GroupKFold.

    LogisticRegression se antrenează iterativ (lbfgs coboară pas cu pas loss-ul). Oprim după k iterații
    (max_iter = k, pornind de fiecare dată de la zero: lbfgs e determinist, deci e chiar starea de la pasul k)
    și măsurăm loss-ul și F1 macro pe training și pe familiile de validation."""
    import warnings
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.metrics import log_loss
    X, y, g = D["text"].to_numpy(object), D["categorie"].to_numpy(object), D["familie"].to_numpy(object)
    E = emb(list(X))
    tr, te = next(GroupKFold(N_EXT).split(X, y, g))
    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        for k in iteratii:
            m = LogisticRegression(C=100, max_iter=k, class_weight="balanced").fit(E[tr], y[tr])
            rows.append({"iterații": k, "loss antrenare": log_loss(y[tr], m.predict_proba(E[tr]), labels=m.classes_),
                         "loss validare": log_loss(y[te], m.predict_proba(E[te]), labels=m.classes_),
                         "F1 antrenare": f1_score(y[tr], m.predict(E[tr]), average="macro"),
                         "F1 validare": f1_score(y[te], m.predict(E[te]), average="macro")})
    return pd.DataFrame(rows)


def exporta_pentru_aplicatie(model: Pipeline, metrici: dict) -> None:
    """LogReg pe bge-m3 = o matrice și un vector: aplicația îl folosește cu numpy, fără scikit-learn."""
    clf = model.named_steps["clf"]
    MODEL_APP.parent.mkdir(parents=True, exist_ok=True)
    MODEL_APP.write_text(json.dumps({
        "descriere": "LogisticRegression pe embeddings bge-m3 (scripts/clasificator.py); p = softmax(W·x + b)",
        "embedding_model": "bge-m3", "clase": clf.classes_.tolist(), "C": clf.C,
        "W": np.round(clf.coef_, 6).tolist(), "b": np.round(clf.intercept_, 6).tolist(), "metrici": metrici,
    }, ensure_ascii=False), encoding="utf-8")


# ---------------------------------------------------------------- rulare

ALES = "bge-m3 + LogReg"


def main():
    import warnings
    warnings.filterwarnings("ignore")
    pd.set_option("display.width", 250, "display.max_columns", 20)
    corpus, emb = vb.incarca_corpus(), vb.Embedder()
    D = date_bucati(corpus)
    print(f"{len(D)} bucăți, {D.uri.nunique()} fișe, {D.familie.nunique()} familii")
    rez, pred = validare(D, emb)
    print(rez.to_string(index=False))
    finale = antreneaza_final(D, emb)
    intrebari = intrebari_cu_categorie()
    T = test_intrebari(finale, intrebari, corpus)
    tab_q = T.pivot_table(index="model", columns="variantă", values="corect", aggfunc="mean", sort=False)
    print(tab_q.round(3).to_string())
    TR = T[T.model == REGULA]
    regula = {
        "nume": REGULA, "combinat": COMBINAT,
        "prefixe": RegulaCod([d["title"] for d in corpus.values()], [d["category"] for d in corpus.values()]).prefixe,
        "acoperire": {v: float((TR[TR["variantă"] == v]["prezis"] != NU_STIE).mean()) for v in VARIANTE_INTREBARE},
        "gresite_cand_raspunde": {v: int(((TR["variantă"] == v) & (TR["prezis"] != NU_STIE) & ~TR["corect"]).sum())
                                  for v in VARIANTE_INTREBARE},
        "fara_raspuns": TR[(TR["variantă"] == "întrebarea întreagă") & (TR["prezis"] == NU_STIE)]["text"].tolist(),
        "greseli_combinat": T[(T.model == COMBINAT) & (T["variantă"] == "întrebarea întreagă") & ~T["corect"]]
                             [["id", "text", "categorie", "prezis"]].to_dict("records"),
    }
    ales = finale[ALES]
    cu_raspuns = [q for q in ec.incarca_intrebari() if q["are_raspuns"]]
    c = ec.Banc(corpus, emb).cautare(250, ec.PROPUS["k1"], ec.PROPUS["b"])
    R = cautare_cu_filtru(c, corpus, cu_raspuns, filtre_cautare(ales, cu_raspuns, corpus=corpus), ec.PROPUS["w_bm25"])
    tab_f = R.groupby("variantă", sort=False)[["Hit@1", "Hit@5", "MRR@10"]].mean()
    print(tab_f.round(3).to_string())
    pr = praguri(ales, intrebari)
    fise = {n: float(pe_fise(pred, n).mean()) for n in finale if n != "cea mai frecventă clasă"}
    imp = amestecat_vs_familii(D)
    baza = R[R["variantă"] == "fără filtru"].sort_values("id")["MRR@10"].to_numpy()
    dif = [dict(zip(("variantă", "dif", "lo", "hi"), (v, *map(float, ec.diferenta(
        baza, R[R["variantă"] == v].sort_values("id")["MRR@10"].to_numpy())))))
        for v in R["variantă"].unique()[1:]]
    R0 = ec.evalueaza(c, cu_raspuns, ec.PROPUS["max_per_fisa"], ec.PROPUS["w_bm25"])
    texte = np.array([q["intrebare"] for q in intrebari], object)
    p = ales.predict_proba(texte)
    greseli = [{"id": q["id"], "întrebare": q["intrebare"], "adevăr": q["categorie"],
                "prezis": str(ales.classes_[r.argmax()]), "probabilitate": round(float(r.max()), 3)}
               for q, r in zip(intrebari, p) if ales.classes_[r.argmax()] != q["categorie"]]
    exemplu = next(q["intrebare"] for q in intrebari if q["id"] == "q001")
    CI = curba_invatare(D, emb)
    curba = (CI.groupby(["model", "fracție"]).agg(familii=("familii", "mean"), bucati=("bucăți", "mean"),
                                                  antrenare=("antrenare", "mean"), validare=("validare", "mean"),
                                                  validare_sd=("validare", "std")).reset_index())
    loss = curba_loss(D, emb)

    OUT.mkdir(parents=True, exist_ok=True)
    rez.to_csv(OUT / "validare.csv", index=False)
    pred.to_csv(OUT / "predictii_bucati.csv", index=False)
    T.to_csv(OUT / "intrebari.csv", index=False)
    R.to_csv(OUT / "cautare_filtru.csv", index=False)
    pc = per_categorie(pred["categorie"], pred[ALES])
    rezultate = {
        "generat": pd.Timestamp.now().isoformat(timespec="seconds"),
        "bucati": len(D), "fise": int(D.uri.nunique()), "familii": int(D.familie.nunique()),
        "bucati_pe_categorie": D.categorie.value_counts().to_dict(), "ales": ALES,
        "validare": rez.round(4).to_dict("records"),
        "fise_corecte_vot": fise,
        "intrebari": [{"model": m, **{v: float(tab_q.loc[m, v]) for v in tab_q.columns}} for m in tab_q.index],
        "n_intrebari": len(intrebari),
        "variante_intrebare": list(VARIANTE_INTREBARE),
        "exemple_variante": {v: f(exemplu) for v, f in VARIANTE_INTREBARE.items()},
        "greseli_intrebari": greseli,
        "regula": regula,
        "impartire": imp.round(4).to_dict("records"),
        "filtru_diferente": dif,
        "curba_invatare": curba.round(4).to_dict("records"),
        "curba_loss": loss.round(4).to_dict("records"),
        "fisa_corecta_fara_filtru": float(R0[R0["metodă"] == "hibrid"]["fișa corectă @1"].mean()),
        "matrice": {"clase": CATEGORII, "valori": confusion_matrix(pred["categorie"], pred[ALES], labels=CATEGORII).tolist()},
        "per_categorie": [{"categorie": k, **{c2: float(v) for c2, v in r.items()}} for k, r in pc.iterrows()],
        "praguri": pr.round(4).to_dict("records"),
        "filtru_cautare": [{"variantă": v, **{m: float(x) for m, x in r.items()}} for v, r in tab_f.iterrows()],
    }
    (OUT / "rezultate.json").write_text(json.dumps(rezultate, ensure_ascii=False, indent=1), encoding="utf-8")
    exporta_pentru_aplicatie(ales, {"F1 macro bucăți": float(rez.set_index("model").loc[ALES, "F1 macro"]),
                                    "acuratețe întrebări RO": float(tab_q.loc[ALES, "întrebarea întreagă"])})


if __name__ == "__main__":
    main()

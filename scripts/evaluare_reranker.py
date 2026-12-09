"""Căutarea cu glosar român → englez pentru BM25 și cu reranker (cross-encoder), fără LLM.

Problema (notebook-ul 03 și 04): întrebările sunt în română, fișele în engleză. Ramura BM25 potrivește aproape
doar codul modelului, iar chunk-ul cu rândul întrebat iese uneori pe locul 6-16, deci nu ajunge în prompt
(5 fragmente). Două remedii, măsurate aici separat și împreună:

  glosar     la textul pentru BM25 se adaugă termenii englezești ai cuvintelor din întrebare („consum” ->
             „power consumption”). Întrebarea originală rămâne; căutarea dense (bge-m3) nu se schimbă.
             Glosarul e scris după etichetele din tabelele fișelor (cele din cel puțin 6 fișe), nu după șabloanele
             întrebărilor de test. Totuși, întrebările de test vin din șabloane cu o singură formulare pe etichetă
             („Cât consumă camera X?”), iar orice glosar rezonabil le acoperă: pe test set-ul, câștigul
             glosarului e optimist. Pe setul automat (în engleză) glosarul nu are ce schimba.
  reranker   bge-reranker-v2-m3 (cross-encoder multilingv, aceeași familie cu bge-m3) citește întrebarea și
             fiecare candidat împreună și le reordonează pe primii N din clasamentul hibrid. Rulează într-un
             server llama.cpp (endpoint /v1/rerank); scorurile se păstrează în data/cache/rerank/.

Metrici, ca în notebook-ul 03: locul primului chunk relevante, Hit@1 / Hit@5 / Hit@7 (5 = câte intră acum în
prompt, 7 = varianta discutată), MRR@10. Seturi: test (RO, 64 cu răspuns), continuări (11, textul de căutare
ca în aplicație, cu primul răspuns al asistentului din cache-ul LLM), automat (EN, 1.000).

Rezultatul a dus la reranking-ul din aplicație (backend/app/reranker.py, 20 de candidați, fără glosar).

Rulare (rădăcina proiectului, venv, Ollama și serviciul reranker din docker compose pornite):
    python scripts/evaluare_reranker.py
Rezultat: reports/reranker/rezultate.csv (un rând pe întrebare × configurație).
"""
import hashlib
import pickle
import re
import sys
import time
import unicodedata
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "scripts"))

import evaluare_cautare as ec  # noqa: E402
import variante_bucati as vb  # noqa: E402
from app import rag, reranker as app_reranker  # noqa: E402
from app.config import settings  # noqa: E402

OUT = ROOT / "reports" / "reranker"
RERANK_URL = settings.rerank_url        # serviciul reranker din docker compose (portul 8090)
RERANK_MODEL = settings.rerank_model

# ---------------------------------------------------------------- glosarul român -> englez (pentru BM25)
# (începuturi de cuvinte în română, fără diacritice) -> termenii din tabelele fișelor. Un „ ” în cheie cere
# cuvinte consecutive („grad de protectie”); un „=” la final cere cuvântul întreg („apa=” nu prinde „aparat”).
# Ordinea nu contează; termenii se adaugă o singură dată.
GLOSAR = [
    # alimentare și consum
    (("consum", "wati", "putere consumata"), "power consumption"),
    (("aliment", "tensiune", "sursa de alimentare"), "power supply"),
    (("adaptor", "alimentator", "transformator"), "power adapter"),
    (("putere",), "power"),
    # mediu și carcasă
    (("temperatur", "grade=", "frig=", "cald=", "caldura"), "temperature"),
    (("umiditat",), "humidity"),
    (("protecti", "rezistent", "etans", "apa=", "praf", "ploaie", "impact", "vandal"), "protection"),
    (("carcas",), "casing"),
    (("material",), "material"),
    (("coroziun",), "anti corrosion"),
    (("altitudin",), "altitude"),
    (("fulger", "trasnet", "supratensiun"), "lightning surge protection"),
    (("greutate", "cantar", "cantareste", "kilogram"), "weight"),
    (("dimensiun", "marime", "gabarit"), "dimensions"),
    (("ambalaj", "cutie"), "packaging"),
    (("culoare",), "color"),
    (("montaj", "montare", "instal", "suport de prindere"), "installation mount"),
    (("certific", "standard"), "certifications standard"),
    # imagine
    (("rezolut", "megapixel"), "resolution"),
    (("senzor",), "image sensor"),
    (("distanta focala", "focala", "obiectiv", "lentil", "zoom"), "lens focal length"),
    (("deschidere", "diafragm", "apertur"), "aperture iris"),
    (("unghi", "camp vizual", "vizualizare"), "field of view angle"),
    (("iluminare minima", "lumina slaba", "lux="), "min illumination"),
    (("infrarosu", "ir=", "iluminare", "iluminator", "led"), "illumination distance illuminator"),
    (("noapte", "zi si noapte"), "day night"),
    (("contralumin",), "blc backlight wdr"),
    (("zgomot",), "noise reduction"),
    (("balans de alb", "balansul de alb"), "white balance"),
    (("obturator",), "shutter"),
    (("ceata",), "defog"),
    (("distorsiun",), "ldc distortion"),
    (("rotire", "rotatie", "oglindire"), "rotation mirror"),
    (("mascare", "confidentialitat"), "privacy masking"),
    # video și audio
    (("compresi", "codare", "codec"), "compression codec"),
    (("cadre", "fps"), "frame rate"),
    (("rata de biti", "debit"), "bit rate"),
    (("flux", "fluxuri", "stream"), "stream"),
    (("microfon",), "mic audio input"),
    (("difuzor", "boxa"), "speaker audio output"),
    (("audio", "sunet"), "audio"),
    # stocare, înregistrare, redare
    (("stoc", "card", "microsd", "memorie"), "storage sd card"),
    (("hard", "hdd", "disc", "disk", "sata"), "hdd disk sata"),
    (("inregistr",), "record recording"),
    (("redare",), "playback"),
    (("copie de rezerva", "backup", "salvare"), "backup"),
    (("decodare", "decodeaz"), "decoding capability"),
    (("cate camere", "canal"), "access channel"),
    (("iesir video", "iesiri video", "monitor", "afisare"), "video output display"),
    (("latime de banda", "banda"), "bandwidth"),
    (("procesor",), "processor"),
    (("sistem de operare",), "operating system"),
    # rețea și porturi
    (("port", "porturi", "mufa", "mufe", "conector"), "port"),
    (("retea", "ethernet", "rj45", "rj 45"), "network port ethernet"),
    (("fibra", "optic"), "optical port fiber"),
    (("viteza",), "speed"),
    (("comutare",), "switching capacity"),
    (("pachet",), "packet forwarding rate"),
    (("adrese mac", "adresa mac"), "mac table"),
    (("nivel",), "layer"),
    (("fara fir", "wireless", "wifi", "wi fi"), "wi-fi wireless"),
    (("protocol",), "protocol"),
    (("aplicati", "telefon", "mobil"), "mobile client app"),
    (("browser",), "browser"),
    # alarme și funcții inteligente
    (("alarm",), "alarm"),
    (("intrar",), "input"),
    (("iesir",), "output"),
    (("miscare",), "motion detection"),
    (("inteligent", "functii ai", "functiile ai"), "intelligence ai smart"),
    (("perimetr", "intruziun", "linie virtuala"), "perimeter protection ivs intrusion tripwire"),
    (("fata", "fete", "faciala", "faciale"), "face"),
    (("numar de inmatriculare", "numere de inmatriculare", "numarul de inmatriculare", "placut", "anpr"),
     "anpr license plate"),
    (("vehicul", "masin", "autoturism"), "vehicle motor vehicle"),
    (("persoan", "oameni", "om="), "human people"),
    (("numarare",), "counting"),
    (("harta termica",), "heat map"),
    # interfoane și control acces
    (("ecran", "display"), "display screen"),
    (("yala", "incuietoare", "deschidere usa", "deschide usa"), "lock unlock door"),
    (("cartel", "card de acces"), "card"),
    (("sonerie",), "door bell"),
    (("buton",), "button"),
    (("resetare", "reset"), "reset button"),
]
def _model(cheie: str) -> str:
    """Expresia regulată a unei chei: început de cuvânt („consum” prinde „consumă”) sau cuvânt întreg („apa=”)."""
    exact = cheie.endswith("=")
    return re.escape(cheie.rstrip("=")).replace(r"\ ", r"\s+") + (r"\b" if exact else r"\w*")


_GLOSAR = [(re.compile(r"\b(?:" + "|".join(_model(k) for k in chei) + ")"), en) for chei, en in GLOSAR]


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower())


def termeni_glosar(intrebare: str) -> list[str]:
    """Termenii englezești pentru cuvintele din întrebare („Cât consumă camera X?” -> [„power consumption”])."""
    text = " " + _norm(intrebare) + " "
    return list(dict.fromkeys(en for regex, en in _GLOSAR if regex.search(text)))


def text_bm25(intrebare: str) -> str:
    """Textul pentru BM25: întrebarea originală plus termenii din glosar."""
    return " ".join([intrebare, *termeni_glosar(intrebare)])


# ---------------------------------------------------------------- rerankerul (server llama.cpp), cu cache

class Reranker:
    """Scorurile bge-reranker-v2-m3 pentru (întrebare, chunk); păstrate pe disc ca a doua rulare să nu mai
    ceară nimic serverului."""

    def __init__(self, url: str = RERANK_URL, model: str = RERANK_MODEL):
        self.url, self.model = url, model
        self.path = ROOT / "data" / "cache" / "rerank" / f"{model}.pkl"
        self.cache = pickle.loads(self.path.read_bytes()) if self.path.exists() else {}
        self.cereri, self.ms = 0, []

    @staticmethod
    def _cheie(intrebare: str, doc: str) -> str:
        return hashlib.sha1(f"{intrebare}\x00{doc}".encode()).hexdigest()

    def scoruri(self, intrebare: str, docs: list[str]) -> list[float]:
        lipsa = [d for d in dict.fromkeys(docs) if self._cheie(intrebare, d) not in self.cache]
        if lipsa:
            t0 = time.perf_counter()
            r = httpx.post(f"{self.url}/v1/rerank", timeout=120,
                           json={"model": self.model, "query": intrebare, "documents": lipsa, "top_n": len(lipsa)})
            r.raise_for_status()
            for res in r.json()["results"]:
                self.cache[self._cheie(intrebare, lipsa[res["index"]])] = float(res["relevance_score"])
            self.cereri += 1
            self.ms.append((time.perf_counter() - t0) * 1000)
        return [self.cache[self._cheie(intrebare, d)] for d in docs]

    def salveaza(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_bytes(pickle.dumps(self.cache))


def reordoneaza(cautare: "ec.Cautare", lista: list[int], intrebare: str, reranker: Reranker, n: int) -> list[int]:
    """Primii n candidați, în ordinea dată de reranker; restul listei rămâne după ei, neschimbat."""
    cand = lista[:n]
    docs = [app_reranker.document(cautare.ch[i][1], cautare.ch[i][2].text) for i in cand]   # ca în aplicație
    s = reranker.scoruri(intrebare, docs)
    return [cand[j] for j in np.argsort(-np.asarray(s), kind="stable")] + lista[n:]


# ---------------------------------------------------------------- evaluarea

# (glosar pentru BM25, câți candidați reordonează rerankerul (0 = fără reranker), greutatea BM25 în RRF (None = cea
# din config.py, 0,25: aleasă în notebook-ul 03 când BM25 potrivea doar codul modelului; cu glosarul are ce potrivi))
CONFIGURATII = {
    "hibrid (acum)": (False, 0, None),
    "+ glosar": (True, 0, None),
    "+ glosar, BM25 0,5": (True, 0, 0.5),
    "+ glosar, BM25 1,0": (True, 0, 1.0),
    "+ reranker (20)": (False, 20, None),
    "+ reranker (30)": (False, 30, None),
    "+ glosar + reranker (20)": (True, 20, None),
    "+ glosar, BM25 0,5 + reranker (20)": (True, 20, 0.5),
}


def evalueaza(cautare: "ec.Cautare", intrebari: list[dict], reranker: Reranker, cfg: dict,
              configuratii: dict = CONFIGURATII) -> pd.DataFrame:
    """Un rând pe întrebare × configurație. q["cautat"] = textul căutării (implicit întrebarea)."""
    texte = [q.get("cautat") or q["intrebare"] for q in intrebari]
    qvec = cautare.emb(texte)
    rows = []
    for qi, (q, text) in enumerate(zip(intrebari, texte)):
        for nume, (glosar, n, w) in configuratii.items():
            lista = cautare.clasamente(text_bm25(text) if glosar else text, cfg["max_per_fisa"],
                                       cfg["w_bm25"] if w is None else w, qvec[qi])[0]["hibrid"]
            if n:
                lista = reordoneaza(cautare, lista, text, reranker, n)
            loc = next((p for p, i in enumerate(lista[:30], 1) if cautare.relevanta(q, i)), None)
            rows.append({"id": q["id"], "tip": q["tip"], "configurație": nume, "loc": loc,
                         "Hit@1": loc == 1, "Hit@5": bool(loc and loc <= 5), "Hit@7": bool(loc and loc <= 7),
                         "MRR@10": 1 / loc if loc and loc <= 10 else 0.0, "glosar": " · ".join(termeni_glosar(text))})
    return pd.DataFrame(rows)


def continuari(cautare: "ec.Cautare", corpus: dict) -> list[dict]:
    """Continuările cu răspuns, cu textul de căutare din aplicație (rag.search_query): primul răspuns al
    asistentului vine din cache-ul LLM al notebook-ului 04 (configurația „acum”)."""
    import evaluare_raspunsuri as er
    llm, cfg = er.LLM(pauza=0), er.CONFIGURATII["acum"]
    text = ec.text_corpus(corpus)
    out = []
    for q in ec.incarca_intrebari(er.CONTINUARI):
        if not q["are_raspuns"]:
            continue
        prima = er.raspunde({"intrebare": q["istoric"]}, cautare, corpus, text, cfg, llm)
        istoric = [{"role": "user", "content": q["istoric"]}, {"role": "assistant", "content": prima["raspuns"]}]
        out.append({**q, "cautat": rag.search_query(q["intrebare"], istoric)})
    if llm.apeluri:
        print(f"  atenție: {llm.apeluri} apeluri noi la LLM pentru primele replici")
    return out


def main():
    import warnings
    warnings.filterwarnings("ignore")
    banc = ec.Banc(vb.incarca_corpus(), vb.Embedder())
    cfg = ec.PROPUS
    cautare = banc.cautare(cfg["max_words"], cfg["k1"], cfg["b"])
    reranker = Reranker()
    seturi = {"test (RO)": [q for q in ec.incarca_intrebari() if q["are_raspuns"]],
              "continuări": continuari(cautare, banc.corpus),
              "automat (EN)": ec.intrebari_automate(banc.corpus)}
    R = []
    for nume, qs in seturi.items():
        t0 = time.perf_counter()
        R.append(evalueaza(cautare, qs, reranker, cfg).assign(set=nume))
        reranker.salveaza()
        print(f"{nume}: {len(qs)} întrebări, {time.perf_counter() - t0:.0f} s, cereri noi la reranker: {reranker.cereri}",
              flush=True)
    R = pd.concat(R, ignore_index=True)
    OUT.mkdir(parents=True, exist_ok=True)
    R.to_csv(OUT / "rezultate.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250, "display.max_columns", 20)
    for nume in seturi:
        print(f"\n{nume}")
        print(ec.tabel(R[R.set == nume], ["configurație"], ["Hit@1", "Hit@5", "Hit@7", "MRR@10"]).to_string())
    if reranker.ms:
        print(f"\nreranker: {reranker.cereri} cereri, timp median {np.median(reranker.ms):.0f} ms, "
              f"p90 {np.percentile(reranker.ms, 90):.0f} ms")


if __name__ == "__main__":
    main()

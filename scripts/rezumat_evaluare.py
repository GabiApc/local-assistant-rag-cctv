"""Rezumatul evaluării pentru pagina Evaluare din interfață: reports/evaluare.json.

Citește rezultatele deja calculate (nu apelează LLM-ul și nici bge-m3):
  reports/cautare/rezultate.csv      scripts/evaluare_cautare.py   (notebook-ul 03)
  reports/reranker/rezultate.csv     scripts/evaluare_reranker.py  (notebook-ul 03, reranking-ul)
  reports/raspunsuri/raspunsuri.csv  scripts/evaluare_raspunsuri.py (notebook-ul 04)
și scrie un singur JSON, servit de backend la GET /api/evaluation. Pagina nu calculează nimic, deci merge
și fără GPU (la prezentare).

Rulare (după cele două scripturi de evaluare):  python scripts/rezumat_evaluare.py
"""
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "scripts"))

import evaluare_cautare as ec  # noqa: E402
import evaluare_raspunsuri as er  # noqa: E402
from app.config import settings  # noqa: E402

REPORTS = ROOT / "reports"
OUT = REPORTS / "evaluare.json"
CONFIG_NUME = {"inițial": "inițial", "propus": "acum"}

# Ce s-a schimbat în aplicație pe baza evaluării și unde e dovada
CONFIGURATIE = [
    {"setare": "limita de bucăți pe fișă (rag_max_per_doc)", "inainte": "3", "acum": "fără limită",
     "dovada": "Toate întrebările cer o singură fișă; limita scotea din prompt bucăți ale fișei corecte. "
               "Mai bine pe ambele seturi de întrebări.", "unde": "notebook 03, secțiunea 5.1"},
    {"setare": "greutatea BM25 în RRF (rag_bm25_weight)", "inainte": "1", "acum": "0,25",
     "dovada": "Pe întrebările în română, BM25 vede aproape doar codul modelului și împingea în jos bucata bună "
               "găsită de bge-m3.", "unde": "notebook 03, secțiunea 5.2"},
    {"setare": "parametrii BM25 (k1, b)", "inainte": "1,5 și 0,75", "acum": "0,5 și 0,3",
     "dovada": "Aleși pe cele 1.000 de întrebări automate: codul repetat și bucățile scurte nu mai câștigă din oficiu.",
     "unde": "notebook 03, secțiunea 5.3"},
    {"setare": "reordonarea candidaților (reranker)", "inainte": "—", "acum": "bge-reranker-v2-m3, primii 20",
     "dovada": "Un cross-encoder citește întrebarea împreună cu fiecare candidat. MRR 0,66 → 0,77 pe întrebările în română și "
               "0,82 → 0,91 pe cele 1.000 în engleză; bucata corectă ajunge în prompt la 68 din 71 de întrebări, față de 63. "
               "Glosarul român → englez pentru BM25 nu a adăugat nimic peste el.",
     "unde": "notebook 03, secțiunea 5.6; notebook 04, secțiunea 3"},
    {"setare": "LLM-ul", "inainte": "qwen3.5:4b", "acum": "qwen3.5:9b",
     "dovada": "Toate cifrele de referință la 88% din întrebări, față de 81% cu 4B; corect cu sursă 83% față de 81% "
               "(diferențe nesigure pe 48 de întrebări). Niciun refuz greșit (4B: două, la întrebări „cum fac...”) și "
               "compară corect la da/nu. Costă ~0,8 s în plus pe răspuns (mediana 2,7 s față de 1,9 s).",
     "unde": "notebook 04, secțiunile 2, 3, 5 și 6"},
    {"setare": "mărimea bucăților (max_words)", "inainte": "250", "acum": "250",
     "dovada": "150 de cuvinte nu aduce nimic pe întrebările în română; nu e nevoie de reingestie.",
     "unde": "notebook 03, secțiunea 5.5"},
    {"setare": "refuz pentru modele necunoscute", "inainte": "—", "acum": "înainte de căutare",
     "dovada": "Codul de model nu apare în documente → refuz direct, în câteva milisecunde, fără alarme false.",
     "unde": "notebook 03, secțiunea 6; notebook 04, secțiunea 2"},
    {"setare": "refuzul „în afara domeniului” la întrebări despre echipamente", "inainte": "lăsat la LLM",
     "acum": "înlocuit în cod cu refuzul obișnuit (tăiat, dacă e lipit după alt răspuns)",
     "dovada": "La „Am uitat parola la NVR / XVR / HCVR. Ce pot face?”, qwen3.5:9b spunea că întrebarea e în afara "
               "domeniului, iar după schimbarea de formulare a lipit acest refuz după cel corect. Acum rămâne doar "
               "„Nu am informații...”. Setul de test are de atunci 12 întrebări "
               "„cum fac...”: la 6 din cele 7 cu răspuns parțial în fișă citarea e corectă, iar 4 din cele 5 fără răspuns "
               "sunt refuzate (a cincea primește un răspuns parțial, cu citări).",
     "unde": "notebook 04, secțiunile 2-3"},
    {"setare": "întrebări de continuare („la el”)", "inainte": "căutare doar după întrebare", "acum": "modelul luat din conversație",
     "dovada": "Bucata corectă ajunge în prompt la 8 din 8 continuări, față de 2 din 8. Când modelul a fost doar propus "
               "de asistent („cel recomandat de tine”, 3 conversații): 1 din 3 corecte. Un răspuns cu citări nu mai e "
               "luat drept refuz (a rezolvat o conversație); la celelalte două, qwen3.5:9b recomandă o familie de "
               "produse (Smart ANPR, ITC) fără cod de model, deși promptul îi cere acum codul. La „camera pe care mi-ai "
               "recomandat-o”, aplicația întreabă atunci care model (răspuns fix), în loc să lase LLM-ul să aleagă unul "
               "din fragmente.",
     "unde": "notebook 04, secțiunea 4"},
    {"setare": "întrebarea de clarificare în prompt (regula 5)", "inainte": "mereu", "acum": "doar fără model",
     "dovada": "qwen3.5:4b întreba „Ai în minte un model anume?” la 19% din răspunsuri, deși modelul era cunoscut; acum 0%.",
     "unde": "notebook 04, secțiunile 3-4"},
    {"setare": "reguli de comunicare (politețe, da/nu, alte mărci)", "inainte": "—",
     "acum": "răspuns fix la politețe; reguli în prompt",
     "dovada": "„mulțumesc”, „foarte tare”: răspuns potrivit la 10 din 10 mesaje, față de 2 din 10 (înainte primeau "
               "refuzul „în afara domeniului” sau repetau răspunsul). Întrebările despre alte mărci: refuzate 3 din 3.",
     "unde": "notebook 04, secțiunea 5"},
    {"setare": "formularea răspunsurilor", "inainte": "regula da/nu mereu în prompt",
     "acum": "regula da/nu doar la întrebările da/nu; „tu”; răspunsul parțial spus deschis",
     "dovada": "„Cum resetez camera ITC413-PW4D-IZ1?” primea „Da, poți reseta camera... deoarece acest buton este inclus "
               "în specificații”. „Da” la o întrebare deschisă: 4 răspunsuri → 0. Trimiterile la documentație în text "
               "(„conform specificațiilor”) au scăzut doar puțin (20 → 16 din 82). Notele n-au scăzut: corect cu sursă 83%.",
     "unde": "notebook 04, secțiunea 5"},
]


def ci(x) -> list[float] | None:
    """[medie, limita de jos, limita de sus] cu interval 95% (bootstrap); None dacă nu sunt valori."""
    x = pd.Series(x).dropna().astype(float)
    if x.empty:
        return None
    return [round(float(v), 4) for v in ec.interval(x.to_numpy())]


RERANKER_CFG = "+ reranker (20)"   # configurația din scripts/evaluare_reranker.py adoptată în aplicație


def cautare() -> dict:
    R = pd.read_csv(REPORTS / "cautare" / "rezultate.csv")
    R = R[R["MRR@10"].notna()]
    RR = pd.read_csv(REPORTS / "reranker" / "rezultate.csv", encoding="utf-8-sig")
    RR = RR[RR["MRR@10"].notna()]
    seturi = []
    for nume in R["set"].unique():
        S = R[R["set"] == nume]
        rows = [{"configuratie": CONFIG_NUME.get(cfg, cfg), "metoda": met,
                 **{m: ci(g[m]) for m in ["MRR@10", "Hit@1", "Hit@5"]}}
                for (cfg, met), g in S.groupby(["configurație", "metodă"], sort=False)]
        # hibrid + reranker: doar în aplicația de acum (aceleași întrebări, din scripts/evaluare_reranker.py)
        rows += [{"configuratie": "acum", "metoda": "reranker", **{m: ci(g[m]) for m in ["MRR@10", "Hit@1", "Hit@5"]}}
                 for _, g in RR[(RR["set"] == nume) & (RR["configurație"] == RERANKER_CFG)].groupby("set")]
        seturi.append({"nume": nume, "n": int(S["id"].nunique()), "rows": rows})
    return {"seturi": seturi}


def verdict(r) -> str:
    if r["tip"] == "politete":       # „mulțumesc”, „foarte tare”: scurt, fără citări, fără refuz (vezi er.puncteaza)
        return "corect" if r["politețe potrivită"] in (True, "True") else "nepotrivit"
    if r["tip"] == "fara_raspuns":
        return "refuz corect" if r["refuz"] else "refuz ratat"
    if r["refuz"]:
        return "refuz greșit"
    if pd.notna(r["corect cu sursă"]):
        return "corect" if r["corect cu sursă"] else "parțial sau fără sursă"
    return "corect" if r["citare corectă"] else "parțial sau fără sursă"     # tehnologie / valori fără cifre


def raspunsuri() -> tuple[dict, dict, list]:
    R = pd.read_csv(REPORTS / "raspunsuri" / "raspunsuri.csv", sep=";", encoding="utf-8-sig")
    for c in ["refuz", "în prompt", "citare corectă", "complet", "corect cu sursă", "are cifre inventate", "clarificare inutilă"]:
        R[c] = R[c].map({True: True, False: False, "True": True, "False": False})
    T = R[R["set"] == "test"]
    A = T[T["configurație"] == "acum"]

    # refuzul (aplicația de acum, test set-ul)
    adevar, prezis = (A["tip"] == "fara_raspuns").to_numpy(), A["refuz"].astype(bool).to_numpy()
    m = ec.matrice(adevar, prezis)
    fara = T[T["tip"] == "fara_raspuns"]
    pe_motiv = [{"motiv": mot, "n": int((fara["motiv"] == mot).sum() / fara["configurație"].nunique()),
                 **{cfg: float(g["refuz"].mean()) for cfg, g in fara[fara["motiv"] == mot].groupby("configurație", sort=False)}}
                for mot in fara["motiv"].unique()]
    poarta = fara[fara["motiv"].isin(["model absent", "alt producător"])]
    refuz = {"matrice": m.to_numpy().astype(int).tolist(), "randuri": list(m.index), "coloane": list(m.columns),
             **{k: round(float(v), 4) for k, v in ec.prf(adevar, prezis).items()},
             "pe_motiv": pe_motiv,
             "refuzuri_gresite": {cfg: int(g["refuz"].sum()) for cfg, g in
                                  T[T["tip"] != "fara_raspuns"].groupby("configurație", sort=False)},
             "timp_modele_necunoscute_ms": {cfg: float(g["ms"].median()) for cfg, g in poarta.groupby("configurație", sort=False)}}

    # metricile pe răspunsuri, pe set și configurație
    metrici = ["în prompt", "citare corectă", "corect cu sursă", "are cifre inventate", "clarificare inutilă"]
    rows = []
    # continuările cu modelul propus de asistent (c10-c12) au rândul lor: „continuări” rămâne setul de la început
    Rm = R.assign(set=R["set"].where(R["motiv"].fillna("") != "model propus de asistent", "continuări (model propus)"))
    for (s, cfg), g in Rm[Rm["tip"] != "fara_raspuns"].groupby(["set", "configurație"], sort=False):
        rows.append({"set": s, "configuratie": cfg, "n": int(len(g)), **{k: ci(g[k]) for k in metrici}})
    l = A[A["etapa"] == "LLM"]
    rasp = {"metrici": metrici, "rows": rows,
            "timp_ms": {"mediana": float(l["ms"].median()), "p90": float(l["ms"].quantile(0.9)),
                        "maxim": float(l["ms"].max())},
            "tokeni_mediana": float(l["tokens"].median())}

    # exemple: aplicația de acum, ambele seturi
    ex = R[R["configurație"] == "acum"]
    exemple = [{"id": r["id"], "set": r["set"], "tip": r["tip"], "motiv": r["motiv"] if pd.notna(r["motiv"]) else "",
                "istoric": r["istoric"] if pd.notna(r["istoric"]) else "", "intrebare": r["intrebare"],
                "raspuns": r["raspuns"], "surse": r["surse"] if pd.notna(r["surse"]) else "",
                "etapa": r["etapa"], "ms": int(r["ms"]), "verdict": verdict(r),
                "in_prompt": None if pd.isna(r["în prompt"]) else bool(r["în prompt"])}
               for _, r in ex.iterrows()]
    return refuz, rasp, exemple


def main():
    import warnings
    warnings.filterwarnings("ignore")
    intrebari, continuari = ec.incarca_intrebari(), ec.incarca_intrebari(er.CONTINUARI)
    comunicare = ec.incarca_intrebari(er.COMUNICARE)
    toate = intrebari + continuari
    refuz, rasp, exemple = raspunsuri()
    rezumat = {
        "generat": datetime.now().isoformat(timespec="minutes"),
        "llm": settings.llm_model, "embed": settings.embed_model,
        "set": {"intrebari": len(intrebari), "cu_raspuns": sum(q["are_raspuns"] for q in intrebari),
                "fara_raspuns": sum(not q["are_raspuns"] for q in intrebari), "continuari": len(continuari),
                "comunicare": len(comunicare),
                "verificate": sum(q["verificat"].strip().lower() == "da" for q in toate), "total": len(toate)},
        "cautare": cautare(), "refuz": refuz, "raspunsuri": rasp, "configuratie": CONFIGURATIE, "exemple": exemple,
    }
    OUT.write_text(json.dumps(rezumat, ensure_ascii=False, indent=1, default=lambda o: None if o is np.nan else o),
                   encoding="utf-8")
    print(f"scris {OUT.relative_to(ROOT)} ({OUT.stat().st_size // 1024} KB, {len(exemple)} exemple)")


if __name__ == "__main__":
    main()

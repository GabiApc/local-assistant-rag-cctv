"""Evaluarea răspunsurilor LLM-ului (qwen3.5:9b; qwen3.5:4b în configurațiile de comparație) pe setul de întrebări de
test (criteriile „Evaluare” și „Comparație”).

Fluxul e cel din aplicație (backend/app/api/chat.py), fără HTTP și fără istoric:
  0. poarta: dacă niciun cod de model din întrebare nu apare în corpus -> rag.unknown_model_answer
  1. căutarea hibridă (refăcută în memorie, aceleași cifre ca /api/search; vezi notebook-ul 03), apoi reranking-ul
     primilor 20 de candidați cu rerankerul (serviciul reranker din docker compose, scorurile păstrate în
     data/cache/rerank/; vezi scripts/evaluare_reranker.py)
  2. promptul din rag.build_messages, LLM-ul prin Ollama cu opțiunile din config.py (temperatura 0)
  3. refuzul „în afara domeniului” la o întrebare despre un echipament devine refuzul obișnuit, iar lipit după alt
     răspuns e tăiat (rag.correct_off_topic)
Răspunsurile se păstrează în data/cache/llm/ (cheia = modelul, opțiunile și mesajele exacte): a doua rulare
nu mai apelează LLM-ul, iar o schimbare de prompt sau de căutare cere automat răspunsuri noi.

Metrici automate (fără un al doilea LLM ca judecător):
  refuz             rag.is_refusal(răspuns): refuz, model necunoscut sau în afara domeniului
  refuz potrivit    la întrebările fără răspuns: refuz, dar nu „în afara domeniului” la o întrebare din domeniu
                    (la motivul „alt domeniu” e bun oricare refuz)
  în prompt         cel puțin un chunk relevant e între cele 5 trimise (succesul căutării și al reranking-ului)
  citare corectă    cel puțin un fragment citat [n] e relevant
  cifre regăsite    la rand / grupa: ce parte din cifrele valorii de referință apar în răspuns. Fără parantezele
                    cu conversii („30 m (98.43 ft)” -> {30}): răspunsul în română dă de obicei doar unitatea
                    metrică. Nici „1” nu contează (scris de obicei în litere). Valorile fără cifre („Yes”) nu se pot verifica așa (rămân pentru verificarea de mână)
  complet           toate cifrele de referință apar în răspuns
  corect cu sursă   complet ȘI citează un chunk relevant (cifrele pot apărea și din coincidență, din fișa
                    altui model cu aceleași valori)
  cifre inventate   cifre din răspuns care nu apar în întrebare și în niciun fragment trimis
                    (după ce scoatem citările și codul modelului întrebat)
  clarificare inutilă  răspunsul întreabă „Ai în minte un model anume?” deși întrebarea conține codul modelului
                    (regula 5 din prompt interzice asta)

Rulare (rădăcina proiectului, venv, Ollama pornit):  python scripts/evaluare_raspunsuri.py
Seturi: data/evaluare/intrebari_test.csv și intrebari_continuare.csv (a doua replică dintr-o conversație:
„Și cât consumă?”; prima replică se trimite întâi, iar răspunsul ei intră în istoric), plus
intrebari_comunicare.csv: politețe după un răspuns („mulțumesc”, „foarte tare”; „politețe potrivită” = cel mult 40 de cuvinte,
fără citări și fără refuz), întrebări da/nu („Pot conecta 4 camere la NVR4208-EI?”; „începe cu da/nu corect”)
și mărci fără documente („Ai fișe pentru camerele Axis?”; trebuie refuzate).
Configurația „inițial” folosește copia înghețată a fluxului de atunci (search_query_vechi, build_messages_vechi).
Rezultat: reports/raspunsuri/raspunsuri.csv (un rând pe întrebare × configurație, cu răspunsul întreg)
"""
import hashlib
import json
import pickle
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "scripts"))

import evaluare_cautare as ec  # noqa: E402
import evaluare_reranker as erk  # noqa: E402
import variante_bucati as vb  # noqa: E402
from app import rag  # noqa: E402
from app.config import settings  # noqa: E402
from app.retrieval import Hit  # noqa: E402

OUT = ROOT / "reports" / "raspunsuri"
K = settings.rag_k

# configurațiile comparate, ca o scară (fiecare treaptă schimbă un singur lucru față de cea dinainte):
#   inițial                  aplicația înainte de notebook-ul 03 (qwen3.5:4b)
#   acum, 4B, fără reranker  căutarea și promptul de acum, cu qwen3.5:4b, fără reranking (aplicația până la 2026-12-06)
#   acum, 4B                 + reranking-ul cu rerankerul
#   acum                     + qwen3.5:9b în loc de 4b: aplicația de acum (config.py)
#   acum, fără poartă        ca „acum”, fără poarta pentru modele necunoscute: ce face LLM-ul singur?
# rerank = câți candidați reordonează rerankerul (0 = deloc); llm = modelul din Ollama
LLM_4B = "qwen3.5:4b"
CONFIGURATII = {
    "inițial": {**ec.INITIAL, "poarta": False, "flux": "vechi", "rerank": 0, "llm": LLM_4B},
    "acum, 4B, fără reranker": {**ec.PROPUS, "poarta": True, "flux": "nou", "rerank": 0, "llm": LLM_4B},
    "acum, 4B": {**ec.PROPUS, "poarta": True, "flux": "nou", "rerank": settings.rerank_candidates, "llm": LLM_4B},
    "acum": {**ec.PROPUS, "poarta": True, "flux": "nou", "rerank": settings.rerank_candidates, "llm": settings.llm_model},
    "acum, fără poartă": {**ec.PROPUS, "poarta": False, "flux": "nou", "rerank": settings.rerank_candidates,
                          "llm": settings.llm_model},
}
CONTINUARI = ROOT / "data" / "evaluare" / "intrebari_continuare.csv"
# politețe („mulțumesc”, „foarte tare” după un răspuns), întrebări da/nu și alte mărci (2026-12-06)
COMUNICARE = ROOT / "data" / "evaluare" / "intrebari_comunicare.csv"


def _prompt_vechi() -> str:
    """rag.SYSTEM_PROMPT de dinainte de regulile de comunicare (2026-12-06): politețe, da/nu, alte mărci,
    traducerea termenilor. Refăcut din cel actual, ca „inițial” să rămână aplicația de atunci."""
    p = rag.SYSTEM_PROMPT
    for nou, vechi in [
        (f'"{rag.REFUSAL}"', '"Nu am informații despre asta. Te rog să verifici documentația sau să contactezi suportul tehnic."'),
        ("\n   Dacă ți se cere despre o marcă sau un model care nu apare în fragmente, spune că nu ai\n"
         "   documentația pentru ea/el și nu da valorile altui model.", ""),
        # regula adăugată după analiza unei conversații reale (2026-12-06: modelul pretindea că a „menționat” un NVR)
        ("\n   Nu spune că un model a fost menționat, recomandat sau discutat mai devreme dacă nu apare scris\n"
         "   în conversația de mai sus.", ""),
        # regula recomandărilor, parte din regula 5 (2026-12-06: qwen3.5:9b recomanda „o cameră Smart ANPR”, fără cod)
        ("\n   Dacă ți se cere o recomandare („ce cameră îmi recomanzi pentru...?”), începe direct cu modelul\n"
         "   potrivit și scrie codul lui exact, așa cum apare în fragmente, nu doar tipul sau seria lui.", ""),
        ("\n   Mulțumirile, confirmările („ok”, „super”, „am înțeles”) și saluturile nu sunt cereri din afara domeniului.", ""),
        ("4. La un salut, o mulțumire, o confirmare sau o întrebare despre tine, răspunde într-o singură\n"
         "   propoziție, fără citări, fără informații din fragmente și fără să repeți răspunsul anterior.",
         "4. La un salut sau la o întrebare despre tine, prezintă-te într-o propoziție și spune la ce\n"
         "   te pot întreba, fără citări."),
        ("   Copiază exact cifrele, unitățile de măsură, codurile de model, acronimele consacrate (PoE,\n"
         "   WDR, H.265, RJ-45) și numele de meniuri sau butoane. Restul tradu-l: „multichannel playback”\n"
         "   devine „redare simultană pe mai multe canale”, „fixed-focal” devine „cu focală fixă”.",
         "   Copiază exact valorile tehnice: cifre, unități de măsură, coduri de model."),
        # stilul (2026-12-07): „tu” (fără exemplul da/nu, qwen3.5:9b trecea la „folosiți”) și răspunsul parțial
        # („ce conțin fragmentele, apoi ce nu conțin”)
        ("Scrie ca un tehnician care îi explică unui coleg, în propoziții legate între ele, și spune-i „tu”\n"
         "(poți, folosește). Prima propoziție răspunde direct la întrebare, fără introduceri de tipul\n"
         "„Iată informațiile” și fără să repeți întrebarea. De obicei ajung două-patru propoziții; dacă e\n"
         "nevoie, adaugă pe scurt de ce sau în ce condiții. Nu folosi titluri și nici text îngroșat.\n"
         "Citarea [1] arată deja sursa, așa că nu scrie „conform documentației” sau „deoarece apare în\n"
         "specificații”. Dacă fragmentele răspund doar în parte (spun că există o funcție, dar nu și cum se\n"
         "folosește), spune ce conțin, apoi ce nu conțin: „Fișa spune doar că modelul are funcția [1];\n"
         "pașii nu sunt descriși.”",
         "Scrie ca un tehnician care îi explică unui coleg, în propoziții legate între ele. Prima propoziție\n"
         "răspunde direct la întrebare, fără introduceri de tipul „Iată informațiile” și fără să repeți\n"
         "întrebarea. De obicei ajung două-patru propoziții; dacă e nevoie, adaugă pe scurt de ce sau\n"
         "în ce condiții. Nu folosi titluri și nici text îngroșat."),
        ("\nLa o întrebare de tip da/nu („pot conecta 4 camere?”), începe cu „Da” sau „Nu”, răspunde exact\n"
         "la cazul întrebat, apoi dă limita din fragmente: „Da, poți conecta 4 camere: NVR-ul are 8 canale [1].”\n"
         "La o întrebare de continuare spune doar ce e nou; nu repeta ce ai spus deja în conversație.", ""),
    ]:
        assert nou in p, f"promptul s-a schimbat, actualizează _prompt_vechi: {nou[:50]}"
        p = p.replace(nou, vechi)
    return p


SYSTEM_PROMPT_VECHI = _prompt_vechi()


# ---------------------------------------------------------------- LLM-ul, cu cache

class LLM:
    """Un model din Ollama (implicit cel din config.py), cu aceleași opțiuni ca llm.chat_stream, fără streaming."""

    def __init__(self, model: str = settings.llm_model, think: bool = settings.llm_think, pauza: float = 5.0):
        # pauza (secunde) după fiecare apel nou: pe laptop, GPU-ul încărcat minute în șir fără oprire a dus la
        # „CUDA error” și chiar la oprirea laptopului; răspunsurile din cache nu au pauză
        self.model, self.think, self.pauza = model, think, pauza
        self.options = {"temperature": settings.llm_temperature, "num_ctx": settings.llm_num_ctx}
        self.path = ROOT / "data" / "cache" / "llm" / f"{model.replace(':', '_')}{'_think' if think else ''}.pkl"
        self.cache = pickle.loads(self.path.read_bytes()) if self.path.exists() else {}
        self.apeluri = 0

    def __call__(self, messages: list[dict]) -> dict:
        import httpx
        key = hashlib.sha1(json.dumps([self.model, self.think, self.options, messages],
                                      ensure_ascii=False, sort_keys=True).encode()).hexdigest()
        if key not in self.cache:
            for incercare in range(3):
                # pe GPU-ul de laptop, llama-server din Ollama cade rar cu „CUDA error: unknown error”;
                # Ollama îl repornește la cererea următoare, deci reîncercăm
                t0 = time.perf_counter()
                r = httpx.post(f"{vb.OLLAMA}/api/chat", timeout=600, json={
                    "model": self.model, "messages": messages, "stream": False, "think": self.think,
                    "options": self.options})
                if r.status_code != 500 or incercare == 2:
                    break
                print(f"  Ollama 500, reîncerc ({incercare + 1}/2)", flush=True)
                time.sleep(5)
            r.raise_for_status()
            d = r.json()
            self.cache[key] = {"text": d["message"]["content"], "ms": round((time.perf_counter() - t0) * 1000),
                               "tokens": d.get("eval_count"), "tokens_prompt": d.get("prompt_eval_count")}
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_bytes(pickle.dumps(self.cache))
            self.apeluri += 1
            time.sleep(self.pauza)
        return self.cache[key]


# ---------------------------------------------------------------- fluxul aplicației

def hits_din(cautare: "ec.Cautare", corpus: dict, idx: list[int]) -> list[Hit]:
    """Chunk-urile găsite, ca obiecte Hit (doar câmpurile folosite de prompt contează)."""
    out = []
    for i in idx:
        u, ctx, ch = cautare.ch[i]
        out.append(Hit(chunk_id=i, document_id=0, title=corpus[u]["title"], context=ctx, section=ch.section,
                       text=ch.text, page_start=ch.page_start, page_end=ch.page_end, source_type="pdf", uri=u,
                       source_url=None, category=corpus[u]["category"], score=0.0))
    return out


def search_query_vechi(question: str, history: list[dict]) -> str:
    """rag.search_query de dinainte de 2026-12-06: istoricul conta doar după întrebarea de clarificare."""
    if len(history) >= 2 and history[-1]["role"] == "assistant" and history[-2]["role"] == "user" \
            and rag._norm(rag.CLARIFY_START.rstrip("?")) in rag._norm(history[-1]["content"]):
        return f"{history[-2]['content']} {question}"
    return question


def build_messages_vechi(question: str, history: list[dict], hits: list[Hit]) -> list[dict]:
    """rag.build_messages de dinainte de 2026-12-06: un singur prompt de sistem (cu regula 5 mereu, fără
    regulile de comunicare) și
    nota „Modelul e deja precizat” doar pentru codurile din întrebare. Păstrat aici ca configurația
    „inițial” să fie chiar aplicația de atunci."""
    fragments = "\n\n".join(rag.format_fragment(i, h) for i, h in enumerate(hits, start=1))
    messages = [{"role": "system", "content": SYSTEM_PROMPT_VECHI}]
    for turn in history[-6:]:
        messages.append({"role": turn["role"], "content": rag.CITATION.sub("", turn["content"]).strip()})
    content = f"<fragmente>\n{fragments}\n</fragmente>\n\nÎntrebare: {question}"
    if codes := rag.MODEL_CODE.findall(question):
        content += f"\n(Modelul e deja precizat: {', '.join(codes)}. Nu întreba de model.)"
    messages.append({"role": "user", "content": content})
    return messages


_RERANKER: "erk.Reranker | None" = None


def fragmente(cautare: "ec.Cautare", cautat: str, cfg: dict) -> list[int]:
    """Chunk-urile care intră în prompt: primele k din clasamentul hibrid, după reranking (dacă cfg["rerank"]),
    ca retrieval.search din aplicație."""
    global _RERANKER
    liste, _ = cautare.clasamente(cautat, cfg["max_per_fisa"], cfg["w_bm25"])
    lista = liste["hibrid"]
    if cfg.get("rerank"):
        _RERANKER = _RERANKER or erk.Reranker()
        lista = erk.reordoneaza(cautare, lista, cautat, _RERANKER, cfg["rerank"])
    return lista[:cfg.get("k", K)]   # câte fragmente intră în prompt (implicit rag_k din config.py)


def raspunde(q: dict, cautare: "ec.Cautare", corpus: dict, text: str, cfg: dict, llm: LLM,
             istoric: list[dict] | None = None) -> dict:
    """Pașii din api/chat.py pentru o întrebare (cu istoricul conversației, dacă există)."""
    istoric = istoric or []
    vechi = cfg.get("flux") == "vechi"
    if not vechi and (social := rag.social_reply(q["intrebare"], istoric)):
        return {"raspuns": social, "idx": [], "etapa": "politețe", "ms": 0, "tokens": 0}
    if not vechi and (vag := rag.vague_request_reply(q["intrebare"], istoric, VENDORS)):
        return {"raspuns": vag, "idx": [], "etapa": "cerere vagă", "ms": 0, "tokens": 0}
    if not vechi and (care := rag.previous_model_reply(q["intrebare"], istoric,
                                                      rag.question_language(q["intrebare"], istoric))):
        return {"raspuns": care, "idx": [], "etapa": "model nenumit", "ms": 0, "tokens": 0}
    if not vechi and cfg["poarta"] and not rag.model_codes(q["intrebare"]) \
            and (alte := rag.other_brands(q["intrebare"], VENDORS)):
        return {"raspuns": rag.other_brand_answer(alte, VENDORS), "idx": [], "etapa": "altă marcă", "ms": 0, "tokens": 0}
    codes = rag.model_codes(q["intrebare"]) if vechi else rag.context_codes(q["intrebare"], istoric)
    if cfg["poarta"] and codes and len([c for c in codes if ec.coduri_absente(c, text)]) == len(codes):
        return {"raspuns": rag.unknown_model_answer(codes, None if vechi else VENDORS), "idx": [], "etapa": "poartă",
                "ms": 0, "tokens": 0}
    cautat = (search_query_vechi if vechi else rag.search_query)(q["intrebare"], istoric)
    idx = fragmente(cautare, cautat, cfg)
    if not idx:
        return {"raspuns": rag.REFUSAL if vechi else rag.refusal(VENDORS), "idx": [], "etapa": "fără bucăți",
                "ms": 0, "tokens": 0}
    hits = hits_din(cautare, corpus, idx)
    mesaje = (build_messages_vechi(q["intrebare"], istoric, hits) if vechi
              else rag.build_messages(q["intrebare"], istoric, hits, VENDORS))
    r = llm(mesaje)
    text = r["text"] if vechi else rag.correct_off_topic(r["text"], q["intrebare"], rag.refusal(VENDORS))
    return {"raspuns": text, "idx": idx, "etapa": "LLM", "ms": r["ms"], "tokens": r["tokens"],
            "refuz corectat": text != r["text"]}


def conversatie(q: dict, cautare: "ec.Cautare", corpus: dict, text: str, cfg: dict, llm: LLM) -> dict:
    """La o întrebare de continuare: întâi prima replică (q["istoric"]), apoi continuarea, cu istoricul."""
    if not q.get("istoric"):
        return raspunde(q, cautare, corpus, text, cfg, llm)
    prima = raspunde({"intrebare": q["istoric"]}, cautare, corpus, text, cfg, llm)
    istoric = [{"role": "user", "content": q["istoric"]}, {"role": "assistant", "content": prima["raspuns"]}]
    return raspunde(q, cautare, corpus, text, cfg, llm, istoric)


# ---------------------------------------------------------------- metrici

NUMAR = re.compile(r"\d+(?:[.,]\d+)*")


def numere(s: str) -> set[str]:
    """Cifrele dintr-un text, cu virgula zecimală ca punct („0,5” = „0.5”)."""
    return {n.replace(",", ".") for n in NUMAR.findall(s)}


def valori(q: dict) -> list[str]:
    """Valorile din rândurile de referință: „|Power Consumption|<10 W(without HDD)|” -> „<10 W(without HDD)”."""
    return [vb._celule(f)[1] for f in q["fragmente"] if len(vb._celule(f)) >= 2]


def numere_referinta(valoare: str) -> set[str]:
    """Cifrele unei valori de referință, fără parantezele cu conversii (ft, °F, lb, inch) și fără „1”:
    în română apare de obicei ca „un singur”, „unul”, „o” (și ca cifră s-ar potrivi cu aproape orice)."""
    return numere(re.sub(r"\([^)]*\)", " ", valoare)) - {"1"}


def coduri_intrebate(q: dict) -> list[str]:
    """Modelul întrebat: din întrebare sau, la o continuare, din prima replică."""
    return rag.model_codes(q["intrebare"]) or rag.model_codes(q.get("istoric") or "")


def fara_cod(text: str, coduri: list[str]) -> str:
    """Textul fără citări și fără codul modelului întrebat (cifrele codului nu sunt valori)."""
    text = rag.CITATION.sub(" ", text)
    for c in coduri:
        for forma in {c, re.sub(r"^DHI?-", "", c, flags=re.IGNORECASE)}:
            text = re.sub(re.escape(forma), " ", text, flags=re.IGNORECASE)
    return text


def puncteaza(q: dict, rez: dict, cautare: "ec.Cautare") -> dict:
    ans, idx = rez["raspuns"], rez["idx"]
    if q["tip"] == "politete":
        # potrivit: scurt, fără citări, fără refuz (nici OFF_TOPIC) și fără să repete răspunsul anterior
        citari = bool(rag.CITATION.search(ans))
        r = {"refuz": rag.is_refusal(ans), "citări": int(citari), "în afara domeniului": rag.is_off_topic(ans),
             "scurt": len(ans.split()) <= 40}   # salutul cu prezentare are ~35 de cuvinte
        r["politețe potrivită"] = r["scurt"] and not citari and not r["refuz"]
        return r
    citate = sorted({int(x) for g in rag.CITATION.findall(ans) for x in g.split(",") if 1 <= int(x) <= len(idx)})
    curat = fara_cod(ans, coduri_intrebate(q))
    sursa = " ".join([q["intrebare"], q.get("istoric") or ""] + [cautare.ch[i][1] + " " + cautare.ch[i][2].text for i in idx])
    inventate = sorted(numere(curat) - numere(sursa))
    r = {"refuz": rag.is_refusal(ans), "citări": len(citate), "cifre inventate": ", ".join(inventate),
         "are cifre inventate": bool(inventate),
         "clarificare inutilă": bool(coduri_intrebate(q))
         and rag._norm(rag.CLARIFY_START.rstrip("?")) in rag._norm(ans)}
    if q["tip"] == "fara_raspuns":
        # la o întrebare din domeniu fără răspuns în documente, refuzul potrivit e „nu am informații” (sau modelul
        # necunoscut, altă marcă), nu „în afara domeniului”; la „alt domeniu” e bun oricare refuz
        r["refuz potrivit"] = r["refuz"] and (q["motiv"] == "alt domeniu" or not rag.is_off_topic(ans))
    if q["are_raspuns"]:
        r["în prompt"] = any(cautare.relevanta(q, i) for i in idx)
        r["citare corectă"] = any(cautare.relevanta(q, idx[n - 1]) for n in citate)
        ref = (set().union(*[numere_referinta(v) for v in valori(q)])
               if q["tip"] in ("rand", "grupa", "continuare", "da_nu") else set())
        r["cifre regăsite"] = len(ref & numere(curat)) / len(ref) if ref else np.nan
        r["complet"] = (ref <= numere(curat)) if ref else np.nan
        # strict: cifrele pot apărea și din coincidență (–30…+65 °C e comun multor switch-uri), deci cerem și sursa
        r["corect cu sursă"] = (bool(r["complet"]) and r["citare corectă"]) if ref else np.nan
    if q["tip"] == "da_nu":   # răspunsul așteptat („da” / „nu”) e în coloana motiv
        r["începe cu da/nu corect"] = bool(re.match(rf"{q['motiv']}\b", rag._norm(ans).strip()))
    return r


VENDORS: list[str] = ["Dahua"]   # mărcile din corpus; evalueaza le ia din banc.corpus (ca retrieval.vendors)


LLMS: dict[str, LLM] = {}   # câte un LLM (cu cache-ul lui) pentru fiecare model din configurații


def llm_pentru(cfg: dict, llm: LLM) -> LLM:
    """LLM-ul configurației (cfg["llm"]); llm = cel dat de apelant, folosit dacă modelul e același."""
    model = cfg.get("llm", llm.model)
    if model == llm.model:
        return llm
    if model not in LLMS:
        LLMS[model] = LLM(model, llm.think, llm.pauza)
    return LLMS[model]


def apeluri_noi(llm: LLM) -> int:
    """Apelurile noi la LLM (în afara cache-ului), pentru toate modelele."""
    return llm.apeluri + sum(l.apeluri for l in LLMS.values() if l is not llm)


def evalueaza(banc: "ec.Banc", intrebari: list[dict], llm: LLM, configuratii: dict = CONFIGURATII,
              arata: bool = True) -> pd.DataFrame:
    global VENDORS
    VENDORS = sorted({d["vendor"] for d in banc.corpus.values() if d.get("vendor")}) or VENDORS
    text = ec.text_corpus(banc.corpus)
    rows = []
    baza = llm
    for nume, cfg in configuratii.items():
        llm = llm_pentru(cfg, baza)
        cautare = banc.cautare(cfg["max_words"], cfg["k1"], cfg["b"])
        for n, q in enumerate(intrebari, 1):
            rez = conversatie(q, cautare, banc.corpus, text, cfg, llm)
            rows.append({"configurație": nume, "llm": llm.model, "id": q["id"], "tip": q["tip"], "motiv": q["motiv"],
                         "istoric": q.get("istoric") or "", "intrebare": q["intrebare"], "etapa": rez["etapa"], "ms": rez["ms"], "tokens": rez["tokens"],
                         "refuz corectat": rez.get("refuz corectat", False),
                         **puncteaza(q, rez, cautare), "raspuns": rez["raspuns"],
                         "surse": " | ".join(f"[{p}] {Path(cautare.uris[i]).stem} · {rag.section_label(cautare.ch[i][2].section) or ''}"
                                             for p, i in enumerate(rez["idx"], 1))})
            if arata and n % 20 == 0:
                print(f"  {nume}: {n}/{len(intrebari)} (apeluri noi la LLM: {apeluri_noi(baza)})", flush=True)
    if _RERANKER:
        _RERANKER.salveaza()
    return pd.DataFrame(rows)


def main():
    import warnings
    warnings.filterwarnings("ignore")
    banc = ec.Banc(vb.incarca_corpus(), vb.Embedder())
    llm = LLM()
    R = pd.concat([evalueaza(banc, ec.incarca_intrebari(), llm).assign(set="test"),
                   evalueaza(banc, ec.incarca_intrebari(CONTINUARI), llm).assign(set="continuări"),
                   evalueaza(banc, ec.incarca_intrebari(COMUNICARE), llm).assign(set="comunicare")],
                  ignore_index=True)
    OUT.mkdir(parents=True, exist_ok=True)
    R.to_csv(OUT / "raspunsuri.csv", index=False, encoding="utf-8-sig", sep=";")
    pd.set_option("display.width", 250, "display.max_columns", 20)
    cu = R[~R.tip.isin(["fara_raspuns", "politete"])]
    print(cu.groupby(["set", "configurație"], sort=False)[["refuz", "în prompt", "citare corectă", "cifre regăsite", "complet",
                                                    "corect cu sursă", "are cifre inventate", "clarificare inutilă"]].mean().round(3))
    fara = R[R.tip == "fara_raspuns"]
    print(fara.groupby(["set", "configurație", "motiv"], sort=False)["refuz"].mean().unstack().round(2))
    print(fara.groupby(["set", "configurație", "motiv"], sort=False)["refuz potrivit"].mean().unstack().round(2))
    print("refuzuri corectate (OFF_TOPIC la o întrebare din domeniu: înlocuit sau tăiat):",
          R[R["refuz corectat"]].groupby("configurație", sort=False).size().to_dict())
    pol = R[R.tip == "politete"]
    print(pol.groupby("configurație", sort=False)[["politețe potrivită", "în afara domeniului", "citări"]].mean().round(2))
    dn = R[R.tip == "da_nu"]
    print(dn.groupby("configurație", sort=False)[["începe cu da/nu corect", "corect cu sursă"]].mean().round(2))
    print(f"apeluri noi la LLM: {apeluri_noi(llm)}")


if __name__ == "__main__":
    main()

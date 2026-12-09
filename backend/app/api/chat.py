"""POST /api/chat: răspunsul asistentului, trimis în timp real (Server-Sent Events).

Format evenimente (o linie `data: {json}` per eveniment):
    {"type": "step",    "id": "cautare", "label": "...", "status": "running" | "done",
                        "detail": "...", "ms": 120, "data": {...}}
                                              un pas al procesării (vezi mai jos), afișat în chat la „Pașii”;
                                              același id trimis din nou actualizează pasul (running -> done)
    {"type": "token",   "content": "..."}     chunks din răspuns, pe măsură ce sunt generate
    {"type": "sources", "items": [...]}       fragmentele citate în răspuns (vezi rag.source_dict)
    {"type": "error",   "message": "..."}     dacă ceva a eșuat
    {"type": "done", "message_id": 12, "model": "...", "latency_ms": 3200, "refusal": false}
                                              sfârșitul răspunsului; message_id = rândul din
                                              tabelul `messages` (lipsește dacă salvarea a eșuat);
                                              refusal = răspunsul e un refuz (rag.is_refusal);
                                              model doar dacă a răspuns LLM-ul, altfel
                                              "fixed": motivul răspunsului fix („formulă de politețe”)

Pașii RAG pentru fiecare întrebare:
  0. politețe: la „mulțumesc”, „ok”, „pa” răspundem direct cu un text fix (rag.social_reply);
     altă marcă: dacă întrebarea pomenește doar mărci fără documente (Hikvision, Axis), spunem că avem
     doar fișe de la mărcile din documente (rag.other_brand_answer);
     model necunoscut: dacă întrebarea conține coduri de model și niciunul nu apare în documente,
     refuzăm direct, fără căutare și fără LLM (rag.unknown_model_answer);
  1. căutare: cele mai relevante chunks din documente (retrieval.py, implicit hibrid), reordonate de reranker
     (reranker.py; pasul „reranking”; dacă serviciul nu răspunde, rămâne ordinea RRF);
  2. generare: LLM-ul primește chunk-urile numerotate și răspunde doar din ele, cu citări (rag.py);
  3. surse: din răspuns extragem numerele citate [1], [3] și trimitem doar acele fragmente.

Fiecare răspuns complet se salvează în istoric (vezi history.py), cu toate chunk-urile găsite
la căutare (nu doar cele citate), util la depanare. Un răspuns oprit de utilizator
(butonul Stop) sau terminat cu eroare nu se salvează.
"""
import json
import logging
import time
from uuid import UUID, uuid4

from fastapi import APIRouter
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from .. import history, llm, rag, retrieval
from ..config import settings

log = logging.getLogger(__name__)
router = APIRouter()


class ChatTurn(BaseModel):
    role: str = Field(pattern="^(user|assistant)$")
    content: str


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    history: list[ChatTurn] = []
    conversation_id: UUID = Field(default_factory=uuid4)   # trimis de frontend; implicit = conversație nouă


def sse(event: dict) -> str:
    return f"data: {json.dumps(event, ensure_ascii=False)}\n\n"


LANG_NAME = {"ro": "română", "en": "engleză"}


def ms_since(t: float) -> int:
    return round((time.perf_counter() - t) * 1000)


def step(id: str, label: str, status: str = "done", detail: str | None = None, ms: int | None = None,
         **data) -> str:
    """Evenimentul unui pas, pentru panoul „Pașii” din chat."""
    event = {"type": "step", "id": id, "label": label, "status": status}
    if detail:
        event["detail"] = detail
    if ms is not None:
        event["ms"] = ms
    if data:
        event["data"] = data
    return sse(event)


def search_details(hits: list[retrieval.Hit], trace: dict) -> list[dict]:
    """Chunk-urile găsite, cu locul și scorul fiecăreia în listele dense, BM25 și RRF (la hybrid) și, după
    reranking, scorul rerankerului (= scorul chunk-ului)."""
    places = {name: {cid: (i + 1, score) for i, (cid, score) in enumerate(trace.get(name, []))}
              for name in ("dense", "bm25", "fused")}
    reranked = "rerank_ms" in trace
    rows = []
    for n, h in enumerate(hits, start=1):
        row = {"n": n, "chunk_id": h.chunk_id, "title": h.title, "section": rag.section_label(h.section),
               "score": h.score}
        for name, key, digits in (("dense", "dense", 3), ("bm25", "bm25", 3), ("fused", "rrf", 4)):
            if h.chunk_id in places[name]:
                row[f"{key}_rank"], score = places[name][h.chunk_id]
                row[f"{key}_score"] = round(score, digits)
        if reranked:
            row["rerank_score"] = round(h.score, 2)
        rows.append(row)
    return rows


@router.post("/chat")
async def chat(req: ChatRequest):
    async def events():
        start = time.perf_counter()
        answer: list[str] = []
        hits: list[retrieval.Hit] = []
        llm_used = False                    # a scris LLM-ul răspunsul? (altfel e un text fix)
        fixed_reason: str | None = None     # de ce s-a răspuns cu un text fix, afișat sub răspuns
        try:
            # 0. analiza întrebării: limba și modelul despre care se întreabă
            t = time.perf_counter()
            history_turns = [t_.model_dump() for t_ in req.history]
            question_codes = rag.model_codes(req.question)
            codes = rag.context_codes(req.question, history_turns)   # din întrebare sau, la o continuare, din istoric
            lang = rag.question_language(req.question, history_turns)  # „ro” sau „en”: textele fixe vin în limba întrebării
            vendors = await retrieval.vendors()
            source = "question" if question_codes else rag.history_context(history_turns, req.question)[1]
            where = {"question": "", "user": " (din conversație)", "assistant": " (propus de asistent mai sus)"}
            codes_text = f"model {', '.join(codes)}{where[source]}" if codes else "niciun cod de model"
            yield step("analiza", "Analiza întrebării", detail=f"Limba {LANG_NAME[lang]} · {codes_text}",
                       ms=ms_since(t), lang=lang, codes=codes, codes_source=source)

            # 0'. reguli fixe, înainte de căutare: dacă una se aplică, răspundem cu un text fix, fără LLM
            t = time.perf_counter()
            rule, fixed = None, None
            # politețe („mulțumesc”, „ok”, „pa”)
            if social := rag.social_reply(req.question, history_turns):
                rule, fixed = "formulă de politețe", social
            # cerere vagă („sunt interesat de o cameră”): întrebăm ce model sau ce vrea să afle
            elif vague := rag.vague_request_reply(req.question, history_turns, vendors):
                rule, fixed = "cerere vagă, fără model și fără detaliu", vague
            # „camera pe care mi-ai recomandat-o”, dar în conversație nu e niciun cod potrivit: întrebăm care model
            elif previous := rag.previous_model_reply(req.question, history_turns, lang):
                rule, fixed = "trimitere la un model propus mai devreme, dar fără cod în conversație", previous
            # altă marcă: întrebarea pomenește doar mărci fără documente (Hikvision, Axis, ...) și niciun cod
            # de model (cu cod decide regula următoare sau LLM-ul: „merge IPC-HF5541E-E cu un switch TP-Link?”)
            elif not question_codes and (others := rag.other_brands(req.question, vendors)):
                rule, fixed = f"altă marcă ({', '.join(others)})", rag.other_brand_answer(others, vendors, lang)
            # model necunoscut: toate codurile de model din întrebare lipsesc din documente (nu și cele luate din
            # răspunsurile asistentului: utilizatorul nu le-a scris, un cod greșit acolo nu e vina lui)
            elif codes and source != "assistant" and len(await retrieval.unknown_codes(codes)) == len(codes):
                rule, fixed = f"model absent din documente ({', '.join(codes)})", \
                    rag.unknown_model_answer(codes, vendors, lang)
            yield step("reguli", "Reguli fixe", ms=ms_since(t), rule=rule,
                       detail=f"Se aplică: {rule} → răspuns fix, fără căutare și fără LLM" if rule
                       else "Nicio regulă nu se aplică → caut în documente")

            if fixed:
                fixed_reason = rule
                answer.append(fixed)
                yield sse({"type": "token", "content": fixed})
            else:
                # 1. căutare
                t = time.perf_counter()
                query = rag.search_query(req.question, history_turns)
                yield step("cautare", "Căutare în documente", "running")
                trace: dict = {}
                hits = await retrieval.search(query, trace=trace)
                docs = len({h.document_id for h in hits})
                how = {"hybrid": "hibrid: sens (bge-m3) + cuvinte cheie (BM25), combinate prin RRF",
                       "dense": "după sens (bge-m3)", "bm25": "cuvinte cheie (BM25)",
                       "fts": "full-text PostgreSQL"}.get(trace.get("strategy"), trace.get("strategy"))
                found = f"{len(hits)} chunks din {docs} documente" if hits else "Niciun chunk găsit"
                details = search_details(hits, trace)
                # cu reranking: căutarea dă candidații, iar tabelul cu fragmentele alese apare la pasul următor
                reranked = "rerank_ms" in trace
                yield step("cautare", "Căutare în documente", ms=ms_since(t) - trace.get("rerank_ms", 0),
                           detail=f"{len(trace.get('fused', []))} candidați · {how}" if reranked else f"{found} · {how}",
                           query=query, query_changed=query != req.question, strategy=trace.get("strategy"),
                           candidates=trace.get("candidates"), bm25_weight=trace.get("bm25_weight"),
                           dense_ms=trace.get("dense_ms"), bm25_ms=trace.get("bm25_ms"),
                           hits=None if reranked else details)
                if reranked:
                    yield step("reordonare", "Reranking (bge-reranker-v2-m3)", ms=trace["rerank_ms"],
                               detail=f"Primii {trace['rerank_candidates']} candidați, citiți împreună cu întrebarea "
                                      f"de {trace['rerank_model']} → {found}",
                               model=trace["rerank_model"], hits=details)
                elif trace.get("rerank_error"):
                    yield step("reordonare", "Reranking (bge-reranker-v2-m3)", "stopped",
                               detail=f"Rerankerul nu a răspuns ({trace['rerank_error']}) → rămâne ordinea RRF")

                if hits:
                    # 2. promptul: instrucțiuni (cu mărcile din documente), istoric, fragmente numerotate
                    t = time.perf_counter()
                    messages = rag.build_messages(req.question, history_turns, hits, vendors,
                                                  await retrieval.has_glossary())
                    used_history = len(messages) - 2
                    chars = sum(len(m["content"]) for m in messages)
                    yield step("prompt", "Construirea promptului", ms=ms_since(t),
                               detail=f"{len(hits)} chunks numerotate · {used_history} mesaje din istoric · "
                                      f"{chars:,} caractere".replace(",", "."),
                               messages=messages)

                    # 3. generare
                    t = time.perf_counter()
                    label = f"Generarea răspunsului ({settings.llm_model})"
                    yield step("generare", label, "running")
                    stats: dict = {}
                    first_token_ms = None
                    llm_used = True
                    # la o întrebare despre un echipament, ținem începutul răspunsului cât poate fi încă refuzul
                    # „în afara domeniului”: dacă e chiar el, îl înlocuim cu refuzul obișnuit (rag.correct_off_topic)
                    held = "" if rag.in_domain(req.question) else None
                    # după aceea ținem doar sfârșitul care poate fi începutul lui OFF_TOPIC: dacă LLM-ul îl lipește
                    # după răspuns, tăiem de acolo (rag.split_off_topic_tail)
                    tail = "" if held is not None else None
                    sent, cut = [], False
                    async for token in llm.chat_stream(messages, stats):
                        if first_token_ms is None:
                            first_token_ms = ms_since(t)
                        answer.append(token)
                        if held is not None:
                            held += token
                            if rag.could_be_off_topic(held):
                                continue
                            token, held = held, None    # alt răspuns: trimitem ce am ținut și continuăm normal
                        if tail is not None:
                            if cut:
                                continue
                            token, tail, cut = rag.split_off_topic_tail(tail + token)
                        if token:
                            sent.append(token)
                            yield sse({"type": "token", "content": token})
                    if tail and held is None:
                        sent.append(tail)
                        yield sse({"type": "token", "content": tail})
                    detail = None
                    if stats.get("output_tokens"):
                        speed = stats["output_tokens"] / max(stats["output_ms"], 1) * 1000
                        detail = (f"{stats['prompt_tokens']} tokeni citiți → {stats['output_tokens']} tokeni scriși "
                                  f"· {speed:.0f} tokeni/s")
                    yield step("generare", label, ms=ms_since(t), detail=detail,
                               first_token_ms=first_token_ms, **stats)
                    if held is not None:    # tot răspunsul a fost ținut: e refuzul „în afara domeniului” (sau gol)
                        full = "".join(answer)
                        corrected = rag.correct_off_topic(full, req.question, rag.refusal(
                            vendors, lang, await retrieval.has_glossary()))
                        if corrected != full:
                            answer[:] = [corrected]
                            yield step("corectie", "Corectarea refuzului",
                                       detail="LLM-ul a spus „în afara domeniului”, dar întrebarea e despre un "
                                              "echipament → refuzul obișnuit")
                        yield sse({"type": "token", "content": "".join(answer)})
                    elif cut:
                        kept = "".join(sent).rstrip()
                        if not kept:    # n-a rămas nimic înaintea lui OFF_TOPIC: refuzul obișnuit
                            kept = rag.refusal(vendors, lang, await retrieval.has_glossary())
                            yield sse({"type": "token", "content": kept})
                        answer[:] = [kept]
                        yield step("corectie", "Corectarea refuzului",
                                   detail="LLM-ul a lipit după răspuns refuzul „în afara domeniului”, deși întrebarea e "
                                          "despre un echipament → l-am tăiat")
                else:   # fără fragmente nu are rost să întrebăm LLM-ul: refuzăm direct
                    fixed_reason = "niciun chunk găsit în documente"
                    answer.append(rag.refusal(vendors, lang, await retrieval.has_glossary()))
                    yield sse({"type": "token", "content": answer[-1]})

            # 4. sursele citate
            t = time.perf_counter()
            full = "".join(answer)
            sources = rag.cited_sources(full, hits)
            if not hits:
                detail = "Răspuns fără chunks → fără surse"
            elif rag.is_refusal(full):
                detail = "Răspunsul e un refuz → nu afișăm surse"
            else:
                cited = ", ".join(f"[{s['n']}]" for s in sources)
                detail = (f"Citate {cited} din {len(hits)} chunks" if sources
                          else f"Nicio citare validă din cele {len(hits)} chunks")
            yield step("surse", "Verificarea citărilor", ms=ms_since(t), detail=detail,
                       cited=[s["n"] for s in sources])
            yield sse({"type": "sources", "items": sources})
        except Exception as e:
            yield sse({"type": "error", "message": str(e)})
            yield sse({"type": "done"})
            return

        latency_ms = round((time.perf_counter() - start) * 1000)
        full = "".join(answer)
        model = settings.llm_model if llm_used else None   # la un text fix, LLM-ul nu a fost întrebat
        done = {"type": "done", "latency_ms": latency_ms, "refusal": rag.is_refusal(full)}
        if model:
            done["model"] = model
        else:
            done["fixed"] = fixed_reason
        try:
            done["message_id"] = await history.save_message(
                conversation_id=req.conversation_id,
                question=req.question,
                answer=full,
                model=model,
                chunk_ids=[h.chunk_id for h in hits],
                latency_ms=latency_ms,
            )
        except Exception:
            # istoricul nu trebuie să strice chat-ul: răspunsul a ajuns deja la utilizator
            log.exception("Nu am putut salva mesajul în istoric")
        yield sse(done)

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},  # fără buffering în nginx
    )

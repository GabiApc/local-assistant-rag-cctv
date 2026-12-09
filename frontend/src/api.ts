// Comunicarea cu backend-ul FastAPI (toate rutele sunt sub /api).

export type Role = 'user' | 'assistant'

export interface ChatTurn {
  role: Role
  content: string
}

/** Un chunk folosit la răspuns: numărul lui ([1], [2]...) și de unde provine. */
export interface Source {
  n: number
  chunk_id: number
  document_id?: number       // lipsește la răspunsurile salvate înainte de gruparea pe fișe
  text?: string              // chunk-ul întreg (markdown), afișat la clic pe citare
  title: string
  section?: string | null
  page_start?: number | null
  page_end?: number | null
  url?: string | null
  score?: number | null
}

export interface Health {
  status: 'ok' | 'degraded'
  database: { ok: boolean; pgvector?: string; documents?: number; chunks?: number; error?: string }
  ollama: {
    ok: boolean
    llm_model?: { name: string; available: boolean }
    embed_model?: { name: string; available: boolean }
    error?: string
  }
}

export async function getHealth(): Promise<Health> {
  const r = await fetch('/api/health')
  if (!r.ok) throw new Error(`HTTP ${r.status}`)
  return r.json()
}

/**
 * Un chunk găsit la căutare, cu locul lui în lista dense, în lista BM25 și după RRF (la căutarea hibridă)
 * și, după reranking, scorul rerankerului.
 */
export interface SearchHit {
  n: number
  chunk_id: number
  title: string
  section?: string | null
  score: number
  dense_rank?: number
  dense_score?: number
  bm25_rank?: number
  bm25_score?: number
  rrf_rank?: number
  rrf_score?: number
  rerank_score?: number
}

/**
 * Un pas din procesarea întrebării (analiză, reguli fixe, căutare, reranking, prompt, generare, citări).
 * Același id poate veni de două ori: întâi „running”, apoi „done” cu detaliile. „stopped” = pas sărit
 * (de exemplu rerankerul nu a răspuns).
 */
export interface Step {
  id: string
  label: string
  status: 'running' | 'done' | 'stopped'
  detail?: string
  ms?: number
  data?: {
    query?: string
    query_changed?: boolean
    strategy?: string
    candidates?: number
    bm25_weight?: number
    dense_ms?: number
    bm25_ms?: number
    hits?: SearchHit[]
    messages?: { role: string; content: string }[]
    [key: string]: unknown
  }
}

/**
 * Ce primim la finalul unui răspuns. message_id lipsește dacă salvarea în istoric a eșuat.
 * model = LLM-ul care a scris răspunsul; la un răspuns fix (fără LLM) lipsește și vine `fixed`, motivul.
 */
export interface DoneInfo {
  message_id?: number
  model?: string
  latency_ms?: number
  refusal?: boolean
  fixed?: string | null
}

type ChatEvent =
  | ({ type: 'step' } & Step)
  | { type: 'token'; content: string }
  | { type: 'sources'; items: Source[] }
  | { type: 'error'; message: string }
  | ({ type: 'done' } & DoneInfo)

export interface StreamHandlers {
  onStep: (step: Step) => void
  onToken: (text: string) => void
  onSources: (items: Source[]) => void
  onError: (message: string) => void
  onDone: (info: DoneInfo) => void
}

export interface ChatRequest {
  question: string
  history: ChatTurn[]
  conversationId: string
}

/**
 * Trimite întrebarea și citește răspunsul în timp real (Server-Sent Events).
 * Folosim fetch + ReadableStream (nu EventSource), pentru că EventSource nu suportă POST.
 */
export async function streamChat(
  req: ChatRequest,
  handlers: StreamHandlers,
  signal?: AbortSignal,
): Promise<void> {
  const r = await fetch('/api/chat', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ question: req.question, history: req.history, conversation_id: req.conversationId }),
    signal,
  })
  if (!r.ok || !r.body) throw new Error(`HTTP ${r.status}`)

  const reader = r.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''

  while (true) {
    const { value, done } = await reader.read()
    if (done) break
    buffer += decoder.decode(value, { stream: true })

    // evenimentele SSE sunt separate de o linie goală
    const parts = buffer.split('\n\n')
    buffer = parts.pop() ?? ''
    for (const part of parts) {
      const line = part.trim()
      if (!line.startsWith('data:')) continue
      const event = JSON.parse(line.slice(5)) as ChatEvent
      if (event.type === 'step') {
        const { type: _, ...step } = event
        handlers.onStep(step)
      } else if (event.type === 'token') handlers.onToken(event.content)
      else if (event.type === 'sources') handlers.onSources(event.items)
      else if (event.type === 'error') handlers.onError(event.message)
      else if (event.type === 'done') { handlers.onDone(event); return }
    }
  }
}

/** 👍 (1) / 👎 (-1) pentru un răspuns salvat; null anulează feedback-ul. */
export async function sendFeedback(messageId: number, value: 1 | -1 | null): Promise<void> {
  const r = await fetch(`/api/messages/${messageId}/feedback`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ value }),
  })
  if (!r.ok) throw new Error(`HTTP ${r.status}`)
}

// ---------- Documente (pagina Date) ----------

export interface DocumentInfo {
  id: number
  source_type: 'pdf' | 'web'
  uri: string
  source_url?: string | null
  title?: string | null
  vendor?: string | null
  category?: string | null
  doc_type?: string | null
  language?: string | null
  n_pages?: number | null
  ingested_at: string
  n_chunks: number
  n_words: number
  /** Doar PDF: ce parte din cuvintele PDF-ului a ajuns în textul extras (0–1), plus paginile cu probleme. */
  quality?: ExtractionQuality | null
}

export interface ExtractionQuality {
  coverage: number
  low_pages: number[]
  empty_pages: number[]
}

export interface DocumentList {
  documents: DocumentInfo[]
  categories: string[]
  doc_types: string[]
}

/** Rezultatul unei încărcări reușite. */
export interface IngestResult {
  id: number
  title: string
  chunks: number
  status: string
  warning?: string | null
}

/** Mesajul de eroare trimis de FastAPI ({ detail: "..." }), altfel codul HTTP. */
async function errorMessage(r: Response): Promise<string> {
  try {
    const body = await r.json()
    if (typeof body.detail === 'string') return body.detail
    if (Array.isArray(body.detail)) return body.detail.map((d: { msg: string }) => d.msg).join('; ')
  } catch { /* răspunsul nu e JSON */ }
  return `Eroare HTTP ${r.status}`
}

export async function listDocuments(): Promise<DocumentList> {
  const r = await fetch('/api/documents')
  if (!r.ok) throw new Error(await errorMessage(r))
  return r.json()
}

export interface DocumentMeta {
  category: string
  title?: string
  vendor?: string
  doc_type?: string
  language?: string
  source_url?: string
}

export async function uploadDocument(file: File, meta: DocumentMeta): Promise<IngestResult> {
  const form = new FormData()
  form.append('file', file)
  for (const [k, v] of Object.entries(meta)) if (v) form.append(k, v)
  const r = await fetch('/api/documents/upload', { method: 'POST', body: form })
  if (!r.ok) throw new Error(await errorMessage(r))
  return r.json()
}

export async function addDocumentUrl(url: string, meta: DocumentMeta): Promise<IngestResult> {
  const r = await fetch('/api/documents/url', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ url, category: meta.category, vendor: meta.vendor, doc_type: meta.doc_type, language: meta.language }),
  })
  if (!r.ok) throw new Error(await errorMessage(r))
  return r.json()
}

/** Categoria propusă de clasificator pentru un document nou (votul chunk-urilor lui). */
export interface CategorySuggestion {
  category: string
  votes: Record<string, number>
  chunks: number
  /** ce parte din chunks votează categoria propusă (0–1) */
  share: number
  probabilities: Record<string, number>
  classes: string[]
  /** cât seamănă documentul cu fișele de training (mediana cosinusului cu cel mai apropiat chunk); null = fără verificare */
  similarity: number | null
  threshold: number | null
  /** false: documentul nu seamănă cu fișele de training, deci categoria propusă nu e de încredere */
  known: boolean | null
}

export async function suggestCategory(src: { file: File } | { url: string }, signal?: AbortSignal): Promise<CategorySuggestion> {
  const form = new FormData()
  if ('file' in src) form.append('file', src.file)
  else form.append('url', src.url)
  const r = await fetch('/api/documents/suggest-category', { method: 'POST', body: form, signal })
  if (!r.ok) throw new Error(await errorMessage(r))
  return r.json()
}

export async function deleteDocument(id: number): Promise<void> {
  const r = await fetch(`/api/documents/${id}`, { method: 'DELETE' })
  if (!r.ok) throw new Error(await errorMessage(r))
}

// ---------- Analiza datelor (pagina Date, backend/app/eda.py) ----------

export interface BoxStats { min: number; q1: number; mediana: number; q3: number; max: number; medie: number; n: number }

export interface DataStats {
  documente: number
  bucati: number
  cuvinte: number
  cuvinte_mediana: number
  max_cuvinte: number
  categorii: string[]
  pe_categorie: {
    categorie: string; fise: number; familii: number; bucati: number
    bucati_pe_fisa: number; procent_bucati: number; cuvinte_mediana: number
  }[]
  limbi: Record<string, number>
  tipuri: Record<string, number>
  producatori: Record<string, number>
  lipsa: { camp: string; lipsa: number; din: number }[]
  calitate: { documente: number; mediana: number | null; trepte: { treapta: string; documente: number }[] }
  lungimi: { pas: number; histograma: { de_la: number; bucati: number }[]; pe_categorie: ({ categorie: string } & BoxStats)[] }
  compozitie: { categorie: string; tabel: number; mixt: number; text: number }[]
  /** Etichetele și cuvintele specifice folosesc doar categoriile cu cel puțin `min_documente` documente. */
  min_documente: number
  categorii_statistici: string[]
  /** Ce parte din fișele fiecărei categorii au eticheta în tabele (0–1). */
  etichete: { eticheta: string; parte: Record<string, number> }[]
  cuvinte_specifice: { categorie: string; cuvinte: { cuvant: string; scor: number }[] }[]
  /** Proiecția PCA a embeddings; un punct = [x, y, indexul categoriei, indexul titlului, secțiunea]. */
  pca: { varianta: [number, number]; titluri: string[]; puncte: [number, number, number, number, string][] } | null
}

export async function getDocumentStats(): Promise<DataStats> {
  const r = await fetch('/api/documents/stats')
  if (!r.ok) throw new Error(await errorMessage(r))
  return r.json()
}

// ---------- Evaluare (pagina Evaluare RAG) ----------

/** [medie, limita de jos, limita de sus] a intervalului de încredere 95% (bootstrap); null = nu se aplică. */
export type Interval = [number, number, number] | null

export interface SearchRow {
  configuratie: 'inițial' | 'acum'
  metoda: 'bm25' | 'dense' | 'hibrid' | 'reranker'
  'MRR@10': Interval
  'Hit@1': Interval
  'Hit@5': Interval
}

export interface AnswerRow {
  set: 'test' | 'continuări'
  configuratie: string
  n: number
  [metric: string]: Interval | string | number
}

export interface EvalExample {
  id: string
  set: 'test' | 'continuări'
  tip: string
  motiv: string
  istoric: string
  intrebare: string
  raspuns: string
  surse: string
  etapa: string
  ms: number
  verdict: 'corect' | 'parțial sau fără sursă' | 'refuz corect' | 'refuz greșit' | 'refuz ratat'
  in_prompt: boolean | null
}

export interface Evaluation {
  generat: string
  llm: string
  embed: string
  set: { intrebari: number; cu_raspuns: number; fara_raspuns: number; continuari: number; verificate: number; total: number }
  cautare: { seturi: { nume: string; n: number; rows: SearchRow[] }[] }
  refuz: {
    matrice: [[number, number], [number, number]]
    precizie: number
    recall: number
    F1: number
    'acuratețe': number
    pe_motiv: ({ motiv: string; n: number } & Record<string, number | string>)[]
    refuzuri_gresite: Record<string, number>
    timp_modele_necunoscute_ms: Record<string, number>
  }
  raspunsuri: {
    metrici: string[]
    rows: AnswerRow[]
    timp_ms: { mediana: number; p90: number; maxim: number }
    tokeni_mediana: number
  }
  configuratie: { setare: string; inainte: string; acum: string; dovada: string; unde: string }[]
  exemple: EvalExample[]
}

export async function getEvaluation(): Promise<Evaluation> {
  const r = await fetch('/api/evaluation')
  if (!r.ok) throw new Error(await errorMessage(r))
  return r.json()
}

// ---------- Clasificator (pagina Clasificator) ----------

export interface ClassifierModelRow {
  model: string
  'acuratețe': number
  'F1 macro': number
  'F1 macro (abatere)': number
  'parametri aleși (cel mai des)': string
  secunde: number
}

export interface ClassifierResults {
  generat: string
  bucati: number
  fise: number
  familii: number
  bucati_pe_categorie: Record<string, number>
  ales: string
  validare: ClassifierModelRow[]
  impartire: { 'împărțire': string; 'F1 macro': number }[]
  fise_corecte_vot: Record<string, number>
  intrebari: ({ model: string } & Record<string, number | string>)[]
  variante_intrebare: string[]
  exemple_variante: Record<string, string>
  n_intrebari: number
  greseli_intrebari: { id: string; 'întrebare': string; 'adevăr': string; prezis: string; probabilitate: number }[]
  // baza fără ML pe întrebări (prefixul codului de model → categoria) și combinația ei cu modelul ales
  regula?: {
    nume: string
    combinat: string
    prefixe: Record<string, string>
    acoperire: Record<string, number>
    gresite_cand_raspunde: Record<string, number>
    fara_raspuns: string[]
    greseli_combinat: { id: string; text: string; categorie: string; prezis: string }[]
  }
  matrice: { clase: string[]; valori: number[][] }
  per_categorie: { categorie: string; precizie: number; recall: number; F1: number; 'bucăți': number }[]
  praguri: { prag: number; acoperire: number; 'corecte din cele cu categorie': number; 'greșite folosite': number }[]
  filtru_cautare: { 'variantă': string; 'Hit@1': number; 'Hit@5': number; 'MRR@10': number }[]
  filtru_diferente: { 'variantă': string; dif: number; lo: number; hi: number }[]
  fisa_corecta_fara_filtru: number
  curba_invatare: { model: string; 'fracție': number; familii: number; bucati: number; antrenare: number; validare: number; validare_sd: number }[]
  curba_loss: { 'iterații': number; 'loss antrenare': number; 'loss validare': number; 'F1 antrenare': number; 'F1 validare': number }[]
  // documentele necunoscute (scripts/documente_necunoscute.py): ce parte din fiecare grup trece de prag, pe semnal
  necunoscute?: {
    semnal_ales: string
    cuantila: number
    praguri: Record<string, number>
    auc: Record<string, number>
    fise_cunoscute: number
    rezumat: ({ grup: string; documente: number } & Record<string, number | string>)[]
    documente: Record<string, number | string>[]
  }
}

export async function getClassifier(): Promise<ClassifierResults> {
  const r = await fetch('/api/classifier')
  if (!r.ok) throw new Error(await errorMessage(r))
  return r.json()
}

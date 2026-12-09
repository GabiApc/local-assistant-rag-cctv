import { useEffect, useRef, useState, type ReactNode } from 'react'

import { sendFeedback, streamChat, type ChatTurn } from '../api.ts'
import { ChatContext, type Conversation, type Feedback, type Message } from './context.ts'

const STORAGE_KEY = 'asistent-cctv:conversatii'
const OLD_KEY = 'asistent-cctv:chat'          // o singură conversație, de dinainte de listă: mutată în listă la prima citire
const PANEL_KEY = 'asistent-cctv:panou'
const MAX_CONVERSATIONS = 50

interface Store {
  currentId: string                 // conversația deschisă; e mereu și în `conversations` (poate fi goală)
  conversations: Conversation[]
}

/** UUID v4. crypto.randomUUID există doar pe https/localhost, deci avem și o variantă pentru acces prin IP. */
function newId(): string {
  if (typeof crypto.randomUUID === 'function') return crypto.randomUUID()
  const b = crypto.getRandomValues(new Uint8Array(16))
  b[6] = (b[6] & 0x0f) | 0x40
  b[8] = (b[8] & 0x3f) | 0x80
  const h = Array.from(b, (x) => x.toString(16).padStart(2, '0')).join('')
  return `${h.slice(0, 8)}-${h.slice(8, 12)}-${h.slice(12, 16)}-${h.slice(16, 20)}-${h.slice(20)}`
}

function emptyConversation(): Conversation {
  const now = Date.now()
  return { id: newId(), messages: [], createdAt: now, updatedAt: now }
}

/** Un răspuns rămas „în curs” (pagina reîncărcată, conversație ștearsă în timp ce se scria) nu mai continuă. */
function settle(messages: Message[], error?: string): Message[] {
  return messages.map((m) => (m.pending ? { ...m, pending: false, ...(error ? { error: m.error ?? error } : { stopped: true }) } : m))
}

function load(): Store {
  try {
    const raw = localStorage.getItem(STORAGE_KEY)
    if (raw) {
      const saved = JSON.parse(raw) as Store
      const conversations = saved.conversations.map((c) => ({
        ...c, messages: settle(c.messages, 'Răspuns întrerupt (pagina a fost reîncărcată).'),
      }))
      // la deschiderea paginii pornim mereu o conversație nouă; cele vechi rămân în listă
      const c = emptyConversation()
      return { currentId: c.id, conversations: [c, ...conversations.filter((x) => x.messages.length > 0)] }
    }
    const old = localStorage.getItem(OLD_KEY)
    if (old) {
      const { conversationId, messages } = JSON.parse(old) as { conversationId: string; messages: Message[] }
      const now = Date.now()
      const prev = { id: conversationId, messages: settle(messages, 'Răspuns întrerupt (pagina a fost reîncărcată).'), createdAt: now, updatedAt: now }
      const c = emptyConversation()
      return { currentId: c.id, conversations: prev.messages.length ? [c, prev] : [c] }
    }
  } catch {
    // date stricate în localStorage: pornim de la zero
  }
  const c = emptyConversation()
  return { currentId: c.id, conversations: [c] }
}

/**
 * Salvează conversația deschisă și cel mult MAX_CONVERSATIONS - 1 conversații cu mesaje, cele mai recente.
 * Dacă nu mai e loc în localStorage (~5 MB; promptul din „Pașii” ocupă cel mai mult), renunță la cele mai vechi.
 */
function save(store: Store) {
  const current = store.conversations.find((c) => c.id === store.currentId)
  let others = store.conversations
    .filter((c) => c.id !== store.currentId && c.messages.length > 0)
    .sort((a, b) => b.updatedAt - a.updatedAt)
    .slice(0, MAX_CONVERSATIONS - 1)
  for (;;) {
    try {
      const conversations = current ? [current, ...others] : others
      localStorage.setItem(STORAGE_KEY, JSON.stringify({ currentId: store.currentId, conversations }))
      localStorage.removeItem(OLD_KEY)
      return
    } catch {
      if (!others.length) return   // nici conversația deschisă singură nu încape: rămâne doar până la reîncărcare
      others = others.slice(0, -1)
    }
  }
}

/**
 * Ține conversațiile deasupra rutelor, ca să nu se piardă la schimbarea paginii, și le salvează în localStorage
 * (doar în acest browser), ca să rămână și după refresh.
 * La deschiderea paginii (sau refresh) pornește o conversație nouă; cele vechi se redeschid din listă.
 * Un răspuns început continuă să se scrie și dacă utilizatorul trece pe altă pagină; se oprește dacă deschide
 * altă conversație sau începe una nouă.
 */
export default function ChatProvider({ children }: { children: ReactNode }) {
  const [store, setStore] = useState<Store>(load)
  const [busy, setBusy] = useState(false)
  const [panelOpen, setPanelOpenState] = useState(() => localStorage.getItem(PANEL_KEY) !== '0')
  const [drawerOpen, setDrawerOpen] = useState(false)
  const abortRef = useRef<AbortController | null>(null)

  // cât timp se scrie un răspuns, salvăm cel mult o dată pe secundă (altfel ar serializa totul la fiecare token)
  const latest = useRef(store)
  const saveTimer = useRef<number | null>(null)
  useEffect(() => {
    latest.current = store
    if (!busy) {
      if (saveTimer.current != null) window.clearTimeout(saveTimer.current)
      saveTimer.current = null
      save(store)
    } else if (saveTimer.current == null) {
      saveTimer.current = window.setTimeout(() => {
        saveTimer.current = null
        save(latest.current)
      }, 1000)
    }
  }, [store, busy])

  const current = store.conversations.find((c) => c.id === store.currentId) ?? store.conversations[0]

  /** Schimbă mesajele unei conversații; `touch` = o întrebare nouă, conversația urcă în capul listei. */
  const updateMessages = (id: string, fn: (prev: Message[]) => Message[], touch = false) =>
    setStore((s) => ({
      ...s,
      conversations: s.conversations.map((c) =>
        c.id === id ? { ...c, messages: fn(c.messages), ...(touch ? { updatedAt: Date.now() } : {}) } : c,
      ),
    }))

  /** Schimbă răspunsul care se scrie acum în conversația `id` (ultimul mesaj, dacă e încă în curs). */
  const updatePending = (id: string, fn: (m: Message) => Message) =>
    updateMessages(id, (prev) => {
      const last = prev[prev.length - 1]
      if (!last?.pending) return prev
      return [...prev.slice(0, -1), fn(last)]
    })

  async function send(question: string) {
    question = question.trim()
    if (!question || busy) return
    const convId = current.id   // răspunsul se scrie în conversația în care a fost pusă întrebarea
    const update = (fn: (m: Message) => Message) => updatePending(convId, fn)
    const history: ChatTurn[] = current.messages.filter((m) => !m.error).map(({ role, content }) => ({ role, content }))
    updateMessages(convId, (prev) => [...prev, { role: 'user', content: question }, { role: 'assistant', content: '', pending: true }], true)
    setBusy(true)
    const controller = new AbortController()
    abortRef.current = controller
    try {
      await streamChat(
        { question, history, conversationId: convId },
        {
          onStep: (step) =>
            update((m) => {
              const steps = m.steps ?? []
              const i = steps.findIndex((x) => x.id === step.id)
              return { ...m, steps: i < 0 ? [...steps, step] : steps.map((x, j) => (j === i ? step : x)) }
            }),
          onToken: (t) => update((m) => ({ ...m, content: m.content + t })),
          onSources: (items) => update((m) => ({ ...m, sources: items })),
          onError: (msg) => update((m) => ({ ...m, error: msg })),
          onDone: (info) =>
            update((m) => ({
              ...m, id: info.message_id, model: info.model, latencyMs: info.latency_ms,
              refusal: info.refusal, fixed: info.fixed,
            })),
        },
        controller.signal,
      )
    } catch (e) {
      if ((e as Error).name === 'AbortError') update((m) => ({ ...m, stopped: true }))
      else update((m) => ({ ...m, error: `Serverul nu a putut fi contactat (${(e as Error).message}).` }))
    } finally {
      update((m) => ({ ...m, pending: false }))
      setBusy(false)
      abortRef.current = null
    }
  }

  function newConversation() {
    abortRef.current?.abort()
    setDrawerOpen(false)
    setStore((s) => {
      const cur = s.conversations.find((c) => c.id === s.currentId)
      if (cur && cur.messages.length === 0) return s   // e deja una nouă
      const c = emptyConversation()
      return { currentId: c.id, conversations: [c, ...s.conversations] }
    })
  }

  function openConversation(id: string) {
    setDrawerOpen(false)
    if (id === store.currentId) return
    abortRef.current?.abort()
    // conversația nouă, încă goală, nu rămâne în listă
    setStore((s) => ({ currentId: id, conversations: s.conversations.filter((c) => c.id === id || c.messages.length > 0) }))
  }

  function deleteConversation(id: string) {
    const removed = store.conversations.find((c) => c.id === id)
    if (id === store.currentId) abortRef.current?.abort()
    setStore((s) => {
      const rest = s.conversations.filter((c) => c.id !== id)
      if (id !== s.currentId) return { ...s, conversations: rest }
      const c = emptyConversation()   // am șters conversația deschisă: rămâi într-una nouă
      return { currentId: c.id, conversations: [c, ...rest.filter((x) => x.messages.length > 0)] }
    })
    return removed
  }

  /** „Anulează” după ștergere; `open` = era conversația deschisă, deci o redeschidem. */
  function restoreConversation(c: Conversation, open: boolean) {
    const restored = { ...c, messages: settle(c.messages) }
    setStore((s) => {
      const rest = s.conversations.filter((x) => x.id !== c.id)
      if (!open) return { ...s, conversations: [...rest, restored] }
      return { currentId: c.id, conversations: [restored, ...rest.filter((x) => x.messages.length > 0)] }
    })
  }

  function setFeedback(messageId: number, value: Feedback) {
    const old = store.conversations.flatMap((c) => c.messages).find((m) => m.id === messageId)?.feedback ?? null
    const next = old === value ? null : value   // al doilea clic pe același buton anulează
    const apply = (f: Feedback | null) =>
      setStore((s) => ({
        ...s,
        conversations: s.conversations.map((c) =>
          c.messages.some((m) => m.id === messageId)
            ? { ...c, messages: c.messages.map((m) => (m.id === messageId ? { ...m, feedback: f } : m)) }
            : c,
        ),
      }))
    apply(next)
    sendFeedback(messageId, next).catch(() => apply(old))   // serverul a refuzat: revenim
  }

  function setPanelOpen(open: boolean) {
    setPanelOpenState(open)
    localStorage.setItem(PANEL_KEY, open ? '1' : '0')
  }

  return (
    <ChatContext
      value={{
        conversationId: current.id,
        messages: current.messages,
        conversations: store.conversations,
        busy,
        send,
        stop: () => abortRef.current?.abort(),
        newConversation,
        openConversation,
        deleteConversation,
        restoreConversation,
        setFeedback,
        panelOpen,
        setPanelOpen,
        drawerOpen,
        setDrawerOpen,
      }}
    >
      {children}
    </ChatContext>
  )
}

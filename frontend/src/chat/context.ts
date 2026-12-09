import { createContext, useContext } from 'react'

import type { ChatTurn, Source, Step } from '../api.ts'

export type Feedback = 1 | -1

export interface Message extends ChatTurn {
  sources?: Source[]
  steps?: Step[]             // pașii procesării, pentru panoul „Pașii”
  error?: string
  pending?: boolean          // răspunsul se scrie chiar acum
  stopped?: boolean          // utilizatorul a apăsat Stop înainte de final
  id?: number                // rândul din tabelul `messages` (necesar pentru feedback)
  model?: string             // LLM-ul care a scris răspunsul (lipsește la un răspuns fix)
  latencyMs?: number
  feedback?: Feedback | null
  refusal?: boolean          // asistentul a refuzat (nu are informația / model necunoscut / în afara domeniului)
  fixed?: string | null      // răspuns fix, fără LLM: motivul („formulă de politețe”)
}

/** O conversație păstrată în browser. Titlul din listă = prima întrebare. */
export interface Conversation {
  id: string                 // același id ajunge în tabelul `messages` (conversation_id)
  messages: Message[]
  createdAt: number          // ms
  updatedAt: number          // ultima întrebare; ordinea din listă
}

export interface ChatState {
  conversationId: string
  messages: Message[]        // ale conversației deschise
  conversations: Conversation[]
  busy: boolean
  send: (question: string) => void
  stop: () => void
  newConversation: () => void
  openConversation: (id: string) => void
  deleteConversation: (id: string) => Conversation | undefined   // întoarce conversația ștearsă, pentru „Anulează”
  restoreConversation: (c: Conversation, open: boolean) => void
  setFeedback: (messageId: number, value: Feedback) => void
  // lista de conversații: pe ecrane mari e o coloană (alegerea se ține minte), pe ecrane mici un sertar
  panelOpen: boolean
  setPanelOpen: (open: boolean) => void
  drawerOpen: boolean
  setDrawerOpen: (open: boolean) => void
}

export const ChatContext = createContext<ChatState | null>(null)

/** Conversațiile (vezi ChatProvider). */
export function useChat(): ChatState {
  const ctx = useContext(ChatContext)
  if (!ctx) throw new Error('useChat trebuie folosit în interiorul <ChatProvider>')
  return ctx
}

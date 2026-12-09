import { useLayoutEffect, useRef, useState, type UIEvent } from 'react'
import Box from '@mui/material/Box'
import Button from '@mui/material/Button'
import ButtonBase from '@mui/material/ButtonBase'
import Drawer from '@mui/material/Drawer'
import Fade from '@mui/material/Fade'
import Snackbar from '@mui/material/Snackbar'
import Typography from '@mui/material/Typography'
import useMediaQuery from '@mui/material/useMediaQuery'
import { useTheme } from '@mui/material/styles'
import ArrowDownwardRoundedIcon from '@mui/icons-material/ArrowDownwardRounded'
import AutoAwesomeOutlinedIcon from '@mui/icons-material/AutoAwesomeOutlined'
import ChatBubbleOutlineRoundedIcon from '@mui/icons-material/ChatBubbleOutlineRounded'

import Composer from '../chat/Composer.tsx'
import ConversationList from '../chat/ConversationList.tsx'
import { AssistantMessage, BotRow, UserMessage } from '../chat/Messages.tsx'
import { useChat, type Conversation } from '../chat/context.ts'
import { ACCENT_TINT } from '../theme.ts'

// întrebări la care fișele au răspunsul (corecte în evaluare, notebook-ul 04); cele de dinainte („Am uitat parola la
// NVR...”, „Cum resetez parola unei camere?”) cereau pași pe care fișele tehnice nu-i conțin
const EXAMPLES = [
  'Ce funcții AI are NVR-ul NVR4208-EI?',
  'Pot conecta 10 camere la NVR4208-EI?',
  'Cum mă conectez prima dată la interfața switch-ului PFS4018-16P-250?',
  'Ce face tehnologia Smart Dual Light la camerele Dahua?',
]

const COLUMN = { maxWidth: 840, mx: 'auto', width: '100%', px: { xs: 2, sm: 3 } } as const
const NEAR_BOTTOM = 80   // px: mai aproape de atât de capăt = „ești la ultimul mesaj”

export default function ChatPage() {
  const {
    conversationId, messages, busy, send, stop, setFeedback,
    deleteConversation, restoreConversation, panelOpen, drawerOpen, setDrawerOpen,
  } = useChat()
  const wide = useMediaQuery(useTheme().breakpoints.up('md'), { noSsr: true })
  const [input, setInput] = useState('')

  // derularea: urmărim răspunsul doar dacă utilizatorul n-a derulat în sus; altfel apare butonul „↓”
  const scrollRef = useRef<HTMLDivElement>(null)
  const stickToBottom = useRef(true)
  const jumping = useRef(false)          // derulare animată spre capăt, pornită de butonul „↓”
  const [atBottom, setAtBottom] = useState(true)
  const shown = useRef(conversationId)

  useLayoutEffect(() => {
    const el = scrollRef.current
    if (!el) return
    const switched = shown.current !== conversationId
    if (switched) {                      // altă conversație: începem de la ultimul ei mesaj
      shown.current = conversationId
      stickToBottom.current = true
    }
    if (stickToBottom.current) el.scrollTop = el.scrollHeight
    if (switched) setAtBottom(true)
  }, [messages, conversationId])

  function onScroll(e: UIEvent<HTMLDivElement>) {
    const el = e.currentTarget
    const near = el.scrollHeight - el.scrollTop - el.clientHeight < NEAR_BOTTOM
    if (jumping.current && !near) return   // încă derulează spre capăt
    jumping.current = false
    stickToBottom.current = near
    setAtBottom(near)
  }

  function toBottom() {
    const el = scrollRef.current
    if (!el) return
    jumping.current = true
    stickToBottom.current = true
    el.scrollTo({ top: el.scrollHeight, behavior: 'smooth' })
  }

  function submit(question: string) {
    if (!question.trim() || busy) return
    stickToBottom.current = true
    send(question)
    setInput('')
  }

  // ștergerea unei conversații se poate anula câteva secunde
  const [deleted, setDeleted] = useState<{ c: Conversation; open: boolean } | null>(null)
  const [undoOpen, setUndoOpen] = useState(false)
  function remove(id: string) {
    const c = deleteConversation(id)
    if (!c) return
    setDeleted({ c, open: id === conversationId })
    setUndoOpen(true)
  }

  const list = <ConversationList onDelete={remove} />

  return (
    <Box sx={{ height: '100%', display: 'flex' }}>
      {wide ? (
        panelOpen && (
          <Box sx={{ width: 272, flexShrink: 0, borderRight: 1, borderColor: 'divider', bgcolor: 'background.default' }}>
            {list}
          </Box>
        )
      ) : (
        <Drawer
          open={drawerOpen}
          onClose={() => setDrawerOpen(false)}
          slotProps={{ paper: { sx: { width: 300, maxWidth: '85vw', backgroundImage: 'none' } } }}
        >
          {list}
        </Drawer>
      )}

      <Box sx={{ flexGrow: 1, minWidth: 0, display: 'flex', flexDirection: 'column' }}>
        <Box sx={{ flexGrow: 1, minHeight: 0, position: 'relative' }}>
          <Box ref={scrollRef} onScroll={onScroll} sx={{ position: 'absolute', inset: 0, overflow: 'auto' }}>
            {/* key: la altă conversație, mesajele se desenează de la zero (fără panouri deschise rămase) */}
            <Box key={conversationId} sx={{ ...COLUMN, pt: 3.5, pb: 4 }}>
              {/* mesajul de bun venit rămâne primul în conversație; exemplele dispar după prima întrebare */}
              <BotRow name="Kemi" first>
                <Typography sx={{ maxWidth: '62ch' }}>
                  Salut, sunt Kemi, asistentul tău AI în sisteme de securitate și CCTV! Răspund folosind documentele încărcate
                  (deocamdată, fișele tehnice). La fiecare răspuns îți arăt din ce document am luat informația.
                </Typography>
                <Typography sx={{ mt: 1.5 }}>Ce vrei să afli?</Typography>

                {messages.length === 0 && (
                  <Box sx={{ mt: 3, maxWidth: 600 }}>
                    <Typography variant="caption" color="textSecondary" sx={{ display: 'block', fontWeight: 560, mb: 1 }}>
                      Exemple de întrebări
                    </Typography>
                    <Box sx={{ display: 'grid', gap: 1 }}>
                      {EXAMPLES.map((q) => (
                        <ButtonBase
                          key={q}
                          onClick={() => submit(q)}
                          sx={{
                            justifyContent: 'flex-start', gap: 1.5, px: 1.25, py: 1, textAlign: 'left',
                            border: 1, borderColor: 'divider', borderRadius: '12px', bgcolor: 'background.paper',
                            transition: 'border-color 150ms, background-color 150ms',
                            '&:hover': { borderColor: 'text.disabled', bgcolor: 'action.hover' },
                          }}
                        >
                          <Box sx={{ width: 30, height: 30, borderRadius: '8px', bgcolor: ACCENT_TINT, color: 'primary.main', display: 'grid', placeItems: 'center', flexShrink: 0 }}>
                            <ChatBubbleOutlineRoundedIcon sx={{ fontSize: 16 }} />
                          </Box>
                          <Typography sx={{ fontSize: '0.9375rem' }}>{q}</Typography>
                        </ButtonBase>
                      ))}
                    </Box>
                  </Box>
                )}
              </BotRow>

              {messages.map((m, i) =>
                m.role === 'user'
                  ? <UserMessage key={i} m={m} />
                  : <AssistantMessage key={i} m={m} onFeedback={setFeedback} />,
              )}
            </Box>
          </Box>

          {/* ai derulat în sus: un buton te duce înapoi la ultimul mesaj (și spune dacă răspunsul încă se scrie) */}
          <Fade in={!atBottom}>
            <ButtonBase
              onClick={toBottom}
              aria-label="Mergi la ultimul mesaj"
              sx={{
                position: 'absolute', bottom: 16, left: '50%', transform: 'translateX(-50%)',
                height: 36, minWidth: 36, px: busy ? 1.5 : 0, gap: 0.75, borderRadius: 999,
                bgcolor: 'background.paper', border: 1, borderColor: 'divider', color: 'text.secondary',
                fontSize: '0.8125rem', fontWeight: 560,
                boxShadow: '0 4px 14px rgba(16, 24, 40, 0.12)',
                '&:hover': { color: 'text.primary', borderColor: 'text.disabled' },
              }}
            >
              <ArrowDownwardRoundedIcon sx={{ fontSize: 18 }} />
              {busy && <span>Răspunsul continuă</span>}
            </ButtonBase>
          </Fade>
        </Box>

        <Box sx={{ borderTop: 1, borderColor: 'divider', flexShrink: 0 }}>
          <Box sx={{ ...COLUMN, pt: 2, pb: 1.5 }}>
            <Composer value={input} onChange={setInput} onSubmit={() => submit(input)} onStop={stop} busy={busy} />
            <Box sx={{ display: 'flex', justifyContent: 'center', mt: 1.25 }}>
              <Typography variant="body2" sx={{ display: 'flex', alignItems: 'center', gap: 0.75, textAlign: 'center' }}>
                <AutoAwesomeOutlinedIcon sx={{ fontSize: 16 }} />
                <span>
                  Kemi poate greși.{' '}
                  <Box component="span" sx={{ color: 'text.secondary' }}>Verifică valorile importante în fișa tehnică.</Box>
                </span>
              </Typography>
            </Box>
          </Box>
        </Box>
      </Box>

      <Snackbar
        open={undoOpen}
        autoHideDuration={6000}
        onClose={(_, reason) => { if (reason !== 'clickaway') setUndoOpen(false) }}
        message="Conversația a fost ștearsă."
        action={
          <Button
            size="small"
            onClick={() => {
              if (deleted) restoreConversation(deleted.c, deleted.open)
              setUndoOpen(false)
            }}
            color="inherit"
            sx={{ fontWeight: 650 }}
          >
            Anulează
          </Button>
        }
      />
    </Box>
  )
}

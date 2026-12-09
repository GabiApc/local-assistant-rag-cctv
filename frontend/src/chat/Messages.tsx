import { createContext, Fragment, useCallback, useContext, useMemo, useState, type ReactNode } from 'react'
import ReactMarkdown, { type Components } from 'react-markdown'
import remarkGfm from 'remark-gfm'
import Alert from '@mui/material/Alert'
import Box from '@mui/material/Box'
import ButtonBase from '@mui/material/ButtonBase'
import IconButton from '@mui/material/IconButton'
import Popover from '@mui/material/Popover'
import Tooltip from '@mui/material/Tooltip'
import Typography from '@mui/material/Typography'
import CheckRoundedIcon from '@mui/icons-material/CheckRounded'
import CloseRoundedIcon from '@mui/icons-material/CloseRounded'
import ContentCopyRoundedIcon from '@mui/icons-material/ContentCopyRounded'
import DescriptionOutlinedIcon from '@mui/icons-material/DescriptionOutlined'
import OpenInNewRoundedIcon from '@mui/icons-material/OpenInNewRounded'
import PersonOutlineRoundedIcon from '@mui/icons-material/PersonOutlineRounded'
import SearchOffRoundedIcon from '@mui/icons-material/SearchOffRounded'
import ThumbDownIcon from '@mui/icons-material/ThumbDown'
import ThumbDownOutlinedIcon from '@mui/icons-material/ThumbDownOutlined'
import ThumbUpIcon from '@mui/icons-material/ThumbUp'
import ThumbUpOutlinedIcon from '@mui/icons-material/ThumbUpOutlined'

import type { Source } from '../api.ts'
import KemiAvatar from '../components/KemiAvatar.tsx'
import { seconds } from '../format.ts'
import { ACCENT_TINT } from '../theme.ts'
import type { Feedback, Message } from './context.ts'
import Steps from './Steps.tsx'

const AVATAR = 32

// ---------- întrebarea utilizatorului: bulă gri în dreapta + avatar ----------

export function UserMessage({ m }: { m: Message }) {
  return (
    <Box sx={{ display: 'flex', justifyContent: 'flex-end', alignItems: 'flex-start', gap: 1.5, mt: 3.5 }}>
      <Box
        sx={(t) => ({
          maxWidth: '75%', px: 2, py: 1.25, borderRadius: '18px',
          bgcolor: '#F2F4F7', whiteSpace: 'pre-wrap', overflowWrap: 'anywhere',
          ...t.applyStyles('dark', { bgcolor: '#22262D' }),
        })}
      >
        <Typography>{m.content}</Typography>
      </Box>
      <Box
        aria-hidden
        sx={{
          width: AVATAR, height: AVATAR, borderRadius: '50%', flexShrink: 0, display: 'grid', placeItems: 'center',
          bgcolor: 'action.selected', color: 'text.secondary', mt: 0.5,
        }}
      >
        <PersonOutlineRoundedIcon fontSize="small" />
      </Box>
    </Box>
  )
}

// ---------- rândul asistentului: avatar în stânga, conținut în dreapta ----------

export function BotRow({ name, first, children }: { name?: string; first?: boolean; children: ReactNode }) {
  return (
    <Box sx={{ display: 'flex', alignItems: 'flex-start', gap: 2, mt: first ? 0 : 3.5 }}>
      <KemiAvatar size={AVATAR} />
      <Box sx={{ minWidth: 0, flexGrow: 1, pt: name ? 0.25 : 0.5 }}>
        {name && <Typography sx={{ fontWeight: 620, mb: 0.75 }}>{name}</Typography>}
        {children}
      </Box>
    </Box>
  )
}

// ---------- citările din răspuns ----------

/**
 * „[2]” sau „[1, 3]” din răspuns devin butoane care deschid chunk-ul citat (doar pentru sursele care există).
 * Același format de citare ca în backend (rag.CITATION).
 * O citare fără sursă (backend-ul nu trimite surse la refuzuri și la formule de politețe, ex. „La revedere! [1]”)
 * se scoate din text, cu spațiul dinaintea ei, ca să nu rămână „[1]” brut.
 * Cât timp răspunsul se scrie, sursele nu au sosit încă: atunci citările rămân ca text.
 */
function linkCitations(text: string, known: Set<number>, final: boolean): string {
  return text.replace(/(\s*)\[(\d+(?:\s*,\s*\d+)*)\](?!\()/g, (all, space: string, group: string) => {
    const nums = group.split(',').map((x) => Number(x.trim()))
    if (!nums.every((n) => known.has(n))) return final ? '' : all
    return space + nums.map((n) => `[${n}](#cit-${n})`).join('')
  })
}

type OpenFragment = (anchor: HTMLElement, n: number) => void

/**
 * Ce trebuie citărilor din markdown. Componentele de mai jos sunt definite o singură dată (nu la fiecare randare):
 * altfel React ar recrea butoanele citărilor la fiecare schimbare, iar fereastra chunk-ului și-ar pierde ancora.
 */
const CiteContext = createContext<{ sources: Source[]; open: number | null; onOpen: OpenFragment } | null>(null)

function MdLink({ href, children }: { href?: string; children?: ReactNode }) {
  const cite = useContext(CiteContext)
  if (cite && href?.startsWith('#cit-')) {
    const n = Number(href.slice(5))
    const title = cite.sources.find((s) => s.n === n)?.title
    // link inline, nu <button>: un buton e „atomic” pe rând, iar punctul de după citare putea rămâne singur pe rândul următor
    return (
      <a
        href="#"
        role="button"
        className="cit"
        aria-label={`Sursa ${n}${title ? `: ${title}` : ''}, vezi chunk-ul`}
        aria-haspopup="dialog"
        aria-expanded={cite.open === n}
        onClick={(e) => { e.preventDefault(); cite.onOpen(e.currentTarget, n) }}
        onKeyDown={(e) => { if (e.key === ' ') { e.preventDefault(); cite.onOpen(e.currentTarget, n) } }}
      >
        {n}
      </a>
    )
  }
  return <a href={href} target="_blank" rel="noreferrer">{children}</a>
}

// tabelele late (fișe tehnice) se derulează orizontal, nu sparg pagina
function MdTable({ children }: { children?: ReactNode }) {
  return <Box sx={{ overflowX: 'auto', my: 1.5 }}><table>{children}</table></Box>
}

const ANSWER_COMPONENTS: Components = { a: MdLink, table: MdTable }

const badgeSx = {
  display: 'inline-flex', alignItems: 'center', justifyContent: 'center', flexShrink: 0,
  minWidth: '1.5em', height: '1.5em', px: '0.3em', borderRadius: '6px',
  fontSize: '0.75rem', fontWeight: 650, lineHeight: 1, color: 'primary.main', bgcolor: ACCENT_TINT,
} as const

const citationSx = {
  display: 'inline', px: '0.45em', py: '0.15em', mx: '0.1em', borderRadius: '6px', whiteSpace: 'nowrap',
  fontSize: '0.72em', fontWeight: 650, lineHeight: 1, verticalAlign: '0.15em', textDecoration: 'none', cursor: 'pointer',
  color: 'primary.main', bgcolor: ACCENT_TINT,
  '&:hover, &[aria-expanded="true"]': { bgcolor: 'primary.main', color: 'primary.contrastText' },
} as const

const markdownSx = {
  minWidth: 0,
  overflowWrap: 'anywhere',
  '& > :first-child': { mt: 0 },
  '& > :last-child': { mb: 0 },
  '& p': { my: 1 },
  '& ul, & ol': { pl: 3, my: 1 },
  '& li': { my: 0.5 },
  '& li > p': { my: 0 },
  '& h1, & h2, & h3, & h4': { fontSize: '1.0625rem', fontWeight: 650, mt: 2.5, mb: 1, lineHeight: 1.35 },
  '& strong': { fontWeight: 650 },
  '& a': { color: 'primary.main', textUnderlineOffset: '2px' },
  '& .cit': citationSx,
  '& code': { fontFamily: 'ui-monospace, "Cascadia Code", Consolas, monospace', fontSize: '0.875em', bgcolor: 'action.hover', px: '0.35em', py: '0.1em', borderRadius: '5px' },
  '& pre': { bgcolor: 'action.hover', p: 1.5, borderRadius: '10px', overflowX: 'auto' },
  '& pre code': { bgcolor: 'transparent', p: 0 },
  '& table': { borderCollapse: 'collapse', fontSize: '0.9375rem' },
  // în celule cuvintele nu se rup („Consu|mption”): coloana se lărgește, iar tabelul se derulează orizontal
  '& th, & td': { border: 1, borderColor: 'divider', px: 1.25, py: 0.75, textAlign: 'left', verticalAlign: 'top', overflowWrap: 'normal' },
  '& th': { bgcolor: 'action.hover', fontWeight: 620 },
  '& blockquote': { mx: 0, my: 1.5, pl: 2, borderLeft: 3, borderColor: 'divider', color: 'text.secondary' },
  '& hr': { border: 0, borderTop: 1, borderColor: 'divider', my: 2 },
} as const

// ---------- chunk-ul citat: valorile din răspuns evidențiate în textul fișei ----------

// un număr care nu face parte dintr-un cod („NVR4208”, „IP67”, „H.265”): 16, 1080, 2.5, 20,000
const NUMBER = /(?<![\p{L}\d.,])\d+(?:[.,]\d+)*/gu

/** Aceeași valoare scrisă în română și în engleză: „2,5” = „2.5”, „20.000” = „20,000”. */
function numberKey(token: string): string {
  if (/^\d{1,3}(?:[.,]\d{3})+$/.test(token)) return token.replace(/[.,]/g, '')
  return token.replace(',', '.')
}

/** Valorile din răspuns (fără citări și fără 0 și 1, care apar peste tot). */
function answerNumbers(answer: string): Set<string> {
  const keys = new Set<string>()
  for (const m of answer.replace(/\[\d+(?:\s*,\s*\d+)*\]/g, ' ').matchAll(NUMBER)) {
    const k = numberKey(m[0])
    if (k !== '0' && k !== '1') keys.add(k)
  }
  return keys
}

function markText(text: string, keys: Set<string>): ReactNode {
  const out: ReactNode[] = []
  let last = 0
  for (const m of text.matchAll(NUMBER)) {
    if (!keys.has(numberKey(m[0]))) continue
    out.push(text.slice(last, m.index), <mark key={m.index}>{m[0]}</mark>)
    last = m.index + m[0].length
  }
  if (!out.length) return text
  out.push(text.slice(last))
  return out
}

function markNode(node: ReactNode, keys: Set<string>): ReactNode {
  if (typeof node === 'string') return markText(node, keys)
  if (Array.isArray(node)) return node.map((x, i) => <Fragment key={i}>{markNode(x, keys)}</Fragment>)
  return node
}

const MarkContext = createContext<Set<string>>(new Set())

function Marked({ children }: { children?: ReactNode }) {
  return <>{markNode(children, useContext(MarkContext))}</>
}

const FRAGMENT_COMPONENTS: Components = {
  p: ({ children }) => <p><Marked>{children}</Marked></p>,
  li: ({ children }) => <li><Marked>{children}</Marked></li>,
  td: ({ children, style }) => <td style={style}><Marked>{children}</Marked></td>,
  th: ({ children, style }) => <th style={style}><Marked>{children}</Marked></th>,
  strong: ({ children }) => <strong><Marked>{children}</Marked></strong>,
  table: MdTable,
}

const markSx = {
  bgcolor: 'rgba(var(--mui-palette-warning-mainChannel) / 0.3)', color: 'inherit',
  borderRadius: '3px', px: '0.15em', fontWeight: 650,
} as const

const fragmentSx = {
  ...markdownSx,
  fontSize: '0.875rem',
  lineHeight: 1.55,
  '& table': { borderCollapse: 'collapse', fontSize: '0.8125rem', width: '100%' },
  '& th, & td': { border: 1, borderColor: 'divider', px: 1, py: 0.5, textAlign: 'left', verticalAlign: 'top', overflowWrap: 'normal' },
  '& mark': markSx,
} as const

/** „System · AI · p. 2”: secțiunea și paginile unui chunk. */
function sourceDetail(s: Source): string {
  const pages = s.page_start
    ? s.page_end && s.page_end !== s.page_start ? `p. ${s.page_start}–${s.page_end}` : `p. ${s.page_start}`
    : null
  return [s.section, pages].filter(Boolean).join(' · ')
}

function FragmentCard({ source: s, keys, onClose }: { source: Source; keys: Set<string>; onClose: () => void }) {
  const text = s.text?.trim()
  const marked = !!text && [...text.matchAll(NUMBER)].some((m) => keys.has(numberKey(m[0])))
  const detail = sourceDetail(s)
  const pdf = s.url?.startsWith('/api/files/')
  return (
    <>
      <Box sx={{ display: 'flex', alignItems: 'flex-start', gap: 1.25, pl: 2, pr: 1, pt: 1.5, pb: 1.25, borderBottom: 1, borderColor: 'divider' }}>
        <Box component="span" sx={{ ...badgeSx, mt: '2px' }}>{s.n}</Box>
        <Box sx={{ minWidth: 0, flexGrow: 1 }}>
          <Typography variant="body2" sx={{ fontWeight: 620, overflowWrap: 'anywhere' }}>{s.title}</Typography>
          {detail && <Typography variant="caption" color="textSecondary" sx={{ display: 'block' }}>{detail}</Typography>}
        </Box>
        <IconButton size="small" onClick={onClose} aria-label="Închide chunk-ul" sx={{ mt: -0.5 }}>
          <CloseRoundedIcon fontSize="small" />
        </IconButton>
      </Box>

      <Box sx={{ px: 2, py: 1.5, overflow: 'auto', flexGrow: 1, ...fragmentSx }}>
        {text ? (
          <MarkContext value={keys}>
            <ReactMarkdown remarkPlugins={[remarkGfm]} components={FRAGMENT_COMPONENTS}>{text}</ReactMarkdown>
          </MarkContext>
        ) : (
          <Typography variant="body2" color="textSecondary">
            Textul chunk-ului nu a fost păstrat pentru acest răspuns (e dinainte ca chunk-urile să fie afișate).
          </Typography>
        )}
      </Box>

      {(marked || s.url) && (
        <Box sx={{ display: 'flex', alignItems: 'center', flexWrap: 'wrap', columnGap: 2, rowGap: 0.5, px: 2, py: 1, borderTop: 1, borderColor: 'divider' }}>
          {marked && (
            <Typography variant="caption" color="textSecondary" sx={{ display: 'flex', alignItems: 'center', gap: 0.75 }}>
              <Box component="mark" sx={{ ...markSx, fontSize: '0.75rem' }}>16</Box>
              valori care apar și în răspuns
            </Typography>
          )}
          <Box sx={{ flexGrow: 1 }} />
          {s.url && (
            <Box
              component="a" href={s.url} target="_blank" rel="noreferrer"
              sx={{
                display: 'inline-flex', alignItems: 'center', gap: 0.5, color: 'primary.main', fontSize: '0.8125rem',
                fontWeight: 560, textDecoration: 'none', '&:hover': { textDecoration: 'underline' },
              }}
            >
              {pdf ? `Deschide PDF-ul${s.page_start ? ` la pagina ${s.page_start}` : ''}` : 'Deschide pagina'}
              <OpenInNewRoundedIcon sx={{ fontSize: 15 }} />
            </Box>
          )}
        </Box>
      )}
    </>
  )
}

// ---------- lista de surse: grupate pe document, fiecare chunk deschide textul lui ----------

interface SourceGroup {
  key: string
  title: string
  url?: string | null
  items: Source[]
}

function groupByDocument(sources: Source[]): SourceGroup[] {
  const groups: SourceGroup[] = []
  for (const s of sources) {
    // răspunsurile salvate înainte de document_id se grupează după titlu
    const key = s.document_id != null ? `d${s.document_id}` : `t${s.title}`
    const g = groups.find((x) => x.key === key)
    if (g) g.items.push(s)
    else groups.push({ key, title: s.title, url: s.url, items: [s] })
  }
  return groups
}

function SourceList({ sources, open, onOpen }: { sources: Source[]; open: number | null; onOpen: OpenFragment }) {
  return (
    <Box sx={{ mt: 2 }}>
      <Typography variant="caption" color="textSecondary" sx={{ fontWeight: 600 }}>Surse</Typography>
      <Box component="ul" sx={{ listStyle: 'none', p: 0, m: 0, mt: 0.75, display: 'grid', gap: 1.25 }}>
        {groupByDocument(sources).map((g) => (
          <Box component="li" key={g.key} sx={{ display: 'flex', gap: 1, minWidth: 0 }}>
            <DescriptionOutlinedIcon sx={{ fontSize: 18, color: 'text.secondary', mt: '2px', flexShrink: 0 }} />
            <Box sx={{ minWidth: 0, flexGrow: 1 }}>
              {g.url ? (
                <Box
                  component="a" href={g.url} target="_blank" rel="noreferrer" title="Deschide documentul"
                  sx={{
                    display: 'inline-flex', alignItems: 'center', gap: 0.5, maxWidth: '100%', borderRadius: '4px',
                    color: 'text.primary', textDecoration: 'none', '&:hover': { textDecoration: 'underline' },
                  }}
                >
                  <Typography variant="body2" noWrap sx={{ fontWeight: 560 }}>{g.title}</Typography>
                  <OpenInNewRoundedIcon sx={{ fontSize: 14, color: 'text.secondary', flexShrink: 0 }} />
                </Box>
              ) : (
                <Typography variant="body2" noWrap sx={{ fontWeight: 560 }}>{g.title}</Typography>
              )}
              <Box sx={{ display: 'flex', flexWrap: 'wrap', gap: 0.5, mt: 0.25, ml: -0.5 }}>
                {g.items.map((s) => (
                  <ButtonBase
                    key={s.n}
                    onClick={(e) => onOpen(e.currentTarget, s.n)}
                    aria-haspopup="dialog"
                    aria-expanded={open === s.n}
                    aria-label={`Sursa ${s.n}: ${sourceDetail(s) || g.title}, vezi chunk-ul`}
                    sx={{
                      gap: 0.75, pl: 0.5, pr: 1, py: 0.375, maxWidth: '100%', borderRadius: '8px',
                      color: 'text.secondary', fontSize: '0.8125rem', textAlign: 'left',
                      '&:hover, &[aria-expanded="true"]': { bgcolor: 'action.hover', color: 'text.primary' },
                    }}
                  >
                    <Box component="span" sx={badgeSx}>{s.n}</Box>
                    <Box component="span" sx={{ overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                      {sourceDetail(s) || 'Chunk'}
                    </Box>
                  </ButtonBase>
                ))}
              </Box>
            </Box>
          </Box>
        ))}
      </Box>
    </Box>
  )
}

// ---------- răspunsul asistentului ----------

/** Indicatorul de lucru: asistentul caută sau scrie răspunsul. */
function Rec({ label }: { label: string }) {
  return (
    <Box role="status" sx={{ display: 'inline-flex', alignItems: 'center', gap: 1, mt: 0.5, color: 'text.secondary', fontSize: '0.875rem' }}>
      <Box
        sx={{
          width: 8, height: 8, borderRadius: '50%', bgcolor: 'primary.main',
          animation: 'rec 1.2s ease-in-out infinite',
          '@keyframes rec': { '0%, 100%': { opacity: 1 }, '50%': { opacity: 0.25 } },
        }}
      />
      {label}
    </Box>
  )
}

/** Sub răspuns: cine l-a scris. Un răspuns fix (regulă, fără LLM) spune ce regulă s-a aplicat. */
function origin(m: Message): string | null {
  if (m.fixed) return `Răspuns fix, fără LLM · ${m.fixed}`
  if (!m.model) return null
  return m.latencyMs != null ? `Generat în ${seconds(m.latencyMs)} de ${m.model}` : `Generat de ${m.model}`
}

function AnswerActions({ m, onFeedback }: { m: Message; onFeedback: (id: number, v: Feedback) => void }) {
  const [copied, setCopied] = useState(false)
  const canCopy = !!navigator.clipboard && !!m.content   // clipboard există doar pe https/localhost
  const id = m.id
  const info = origin(m)

  const copy = () =>
    navigator.clipboard.writeText(m.content).then(() => {
      setCopied(true)
      setTimeout(() => setCopied(false), 1500)
    })

  return (
    <Box sx={{ display: 'flex', alignItems: 'center', flexWrap: 'wrap', mt: 1, ml: -1, color: 'text.secondary' }}>
      {canCopy && (
        <Tooltip title={copied ? 'Copiat' : 'Copiază răspunsul'}>
          <IconButton size="small" color="inherit" onClick={copy} aria-label="Copiază răspunsul">
            {copied ? <CheckRoundedIcon fontSize="inherit" /> : <ContentCopyRoundedIcon fontSize="inherit" />}
          </IconButton>
        </Tooltip>
      )}
      {id != null && (
        <>
          <Tooltip title="Răspuns bun">
            <IconButton
              size="small" aria-label="Răspuns bun" aria-pressed={m.feedback === 1}
              onClick={() => onFeedback(id, 1)}
              sx={{ color: m.feedback === 1 ? 'success.main' : 'inherit' }}
            >
              {m.feedback === 1 ? <ThumbUpIcon fontSize="inherit" /> : <ThumbUpOutlinedIcon fontSize="inherit" />}
            </IconButton>
          </Tooltip>
          <Tooltip title="Răspuns greșit">
            <IconButton
              size="small" aria-label="Răspuns greșit" aria-pressed={m.feedback === -1}
              onClick={() => onFeedback(id, -1)}
              sx={{ color: m.feedback === -1 ? 'error.main' : 'inherit' }}
            >
              {m.feedback === -1 ? <ThumbDownIcon fontSize="inherit" /> : <ThumbDownOutlinedIcon fontSize="inherit" />}
            </IconButton>
          </Tooltip>
        </>
      )}
      {info && <Typography variant="caption" sx={{ ml: 1 }}>{info}</Typography>}
    </Box>
  )
}

export function AssistantMessage({ m, onFeedback }: { m: Message; onFeedback: (id: number, v: Feedback) => void }) {
  const sources = useMemo(() => m.sources ?? [], [m.sources])
  const known = useMemo(() => new Set(sources.map((s) => s.n)), [sources])
  const numbers = useMemo(() => answerNumbers(m.content), [m.content])

  // chunk-ul deschis: ancora (citarea sau rândul din surse) rămâne după închidere, pentru animația de ieșire
  const [fragment, setFragment] = useState<{ anchor: HTMLElement; n: number } | null>(null)
  const [fragmentOpen, setFragmentOpen] = useState(false)
  const openFragment = useCallback<OpenFragment>((anchor, n) => {
    setFragment({ anchor, n })
    setFragmentOpen(true)
  }, [])
  const openN = fragmentOpen ? fragment?.n ?? null : null
  const cite = useMemo(() => ({ sources, open: openN, onOpen: openFragment }), [sources, openN, openFragment])
  const shown = sources.find((s) => s.n === fragment?.n)

  const steps = m.steps ?? []
  const running = m.pending ? steps.find((s) => s.status === 'running') : undefined
  const final = !m.pending && !m.error && !m.stopped
  const refusal = final && m.refusal

  const answer = m.content && (
    <CiteContext value={cite}>
      <Box sx={markdownSx}>
        <ReactMarkdown remarkPlugins={[remarkGfm]} components={ANSWER_COMPONENTS}>
          {linkCitations(m.content, known, final)}
        </ReactMarkdown>
      </Box>
    </CiteContext>
  )

  return (
    <BotRow>
      {steps.length > 0 && <Steps steps={steps} pending={m.pending} totalMs={m.latencyMs} />}
      {/* refuzul (informația nu e în documente) arată altfel decât un răspuns, ca să nu fie luat drept unul */}
      {refusal ? (
        <Box
          sx={{
            display: 'flex', alignItems: 'flex-start', gap: 1.25, px: 1.75, py: 1.25,
            border: 1, borderColor: 'divider', borderRadius: '12px', bgcolor: 'action.hover',
          }}
        >
          <SearchOffRoundedIcon sx={{ fontSize: 20, color: 'text.secondary', mt: '3px', flexShrink: 0 }} />
          {answer}
        </Box>
      ) : answer}
      {m.pending && <Rec label={m.content ? 'Scrie răspunsul' : running?.label ?? 'Caut în documente'} />}
      {m.error && <Alert severity="error" variant="outlined" sx={{ mt: 1 }}>{m.error}</Alert>}
      {m.stopped && <Typography variant="caption" color="textSecondary" sx={{ display: 'block', mt: 0.5 }}>Oprit înainte de final.</Typography>}
      {sources.length > 0 && <SourceList sources={sources} open={openN} onOpen={openFragment} />}
      {!m.pending && m.content && <AnswerActions m={m} onFeedback={onFeedback} />}

      <Popover
        open={fragmentOpen && !!shown}
        anchorEl={fragment?.anchor}
        onClose={() => setFragmentOpen(false)}
        anchorOrigin={{ vertical: 'bottom', horizontal: 'left' }}
        transformOrigin={{ vertical: 'top', horizontal: 'left' }}
        marginThreshold={12}
        slotProps={{
          paper: {
            role: 'dialog',
            'aria-label': shown ? `Chunk-ul ${shown.n}: ${shown.title}` : undefined,
            sx: {
              mt: 0.75, width: 500, maxWidth: 'calc(100vw - 24px)', maxHeight: 'min(480px, 70vh)',
              display: 'flex', flexDirection: 'column',
              border: 1, borderColor: 'divider', borderRadius: '14px', backgroundImage: 'none',
              boxShadow: '0 12px 32px rgba(16, 24, 40, 0.14)',
            },
          },
        }}
      >
        {shown && <FragmentCard source={shown} keys={numbers} onClose={() => setFragmentOpen(false)} />}
      </Popover>
    </BotRow>
  )
}

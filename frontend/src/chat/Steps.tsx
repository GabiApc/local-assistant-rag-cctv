import { useState } from 'react'
import Box from '@mui/material/Box'
import ButtonBase from '@mui/material/ButtonBase'
import CircularProgress from '@mui/material/CircularProgress'
import Collapse from '@mui/material/Collapse'
import Typography from '@mui/material/Typography'
import CheckCircleRoundedIcon from '@mui/icons-material/CheckCircleRounded'
import ExpandMoreRoundedIcon from '@mui/icons-material/ExpandMoreRounded'
import RemoveCircleOutlineRoundedIcon from '@mui/icons-material/RemoveCircleOutlineRounded'
import RouteRoundedIcon from '@mui/icons-material/RouteRounded'

import type { SearchHit, Step } from '../api.ts'
import { seconds } from '../format.ts'

/** Durata unui pas: sub o secundă în ms („120 ms”), altfel în secunde („2,4 s”). */
function duration(ms: number): string {
  return ms < 1000 ? `${ms} ms` : seconds(ms)
}

const monoSx = { fontFamily: 'ui-monospace, "Cascadia Code", Consolas, monospace', fontSize: '0.78rem' } as const

/** Un buton-text mic care deschide/închide un detaliu („Vezi promptul”). */
function Toggle({ open, onClick, children }: { open: boolean; onClick: () => void; children: string }) {
  return (
    <ButtonBase
      onClick={onClick}
      aria-expanded={open}
      sx={{ gap: 0.25, mt: 0.5, borderRadius: '6px', color: 'primary.main', fontSize: '0.8125rem', fontWeight: 550 }}
    >
      {children}
      <ExpandMoreRoundedIcon sx={{ fontSize: 18, transition: 'transform 200ms', transform: open ? 'rotate(180deg)' : 'none' }} />
    </ButtonBase>
  )
}

// ---------- detaliile căutării: ce chunks au intrat în prompt și de unde au venit ----------

function place(rank?: number, score?: number) {
  return rank ? `#${rank} (${score?.toLocaleString('ro-RO')})` : '—'
}

/** Chunk-urile alese: locul în listele dense, BM25 și RRF și, după reranking, scorul rerankerului. */
function HitsTable({ hits }: { hits: SearchHit[] }) {
  const hybrid = hits.some((h) => h.rrf_rank != null)
  const reranked = hits.some((h) => h.rerank_score != null)
  return (
    <Box sx={{ overflowX: 'auto', mt: 0.75 }}>
      <Box
        component="table"
        sx={{
          borderCollapse: 'collapse', fontSize: '0.8rem', width: '100%',
          '& th, & td': { px: 1, py: 0.5, textAlign: 'left', borderBottom: 1, borderColor: 'divider', whiteSpace: 'nowrap' },
          '& th': { color: 'text.secondary', fontWeight: 600 },
          '& td.doc': { whiteSpace: 'normal', minWidth: 200 },
        }}
      >
        <thead>
          <tr>
            <th>#</th>
            <th>Chunk</th>
            {hybrid && <th title="Locul și similaritatea cosinus în lista după sens">Dense</th>}
            {hybrid && <th title="Locul și scorul în lista după cuvinte cheie">BM25</th>}
            {hybrid && <th title="Locul și scorul după combinarea celor două liste (RRF)">RRF</th>}
            {reranked
              ? <th title="Scorul rerankerului pentru perechea întrebare + chunk (mai mare = mai relevant)">Reranker</th>
              : !hybrid && <th>Scor</th>}
          </tr>
        </thead>
        <tbody>
          {hits.map((h) => (
            <tr key={h.chunk_id}>
              <td>[{h.n}]</td>
              <td className="doc">
                {h.title}
                {h.section && <Box component="span" sx={{ color: 'text.secondary' }}> · {h.section}</Box>}
              </td>
              {hybrid && <td>{place(h.dense_rank, h.dense_score)}</td>}
              {hybrid && <td>{place(h.bm25_rank, h.bm25_score)}</td>}
              {hybrid && <td>{place(h.rrf_rank, h.rrf_score)}</td>}
              {reranked
                ? <td>{h.rerank_score?.toLocaleString('ro-RO')}</td>
                : !hybrid && <td>{h.score.toLocaleString('ro-RO')}</td>}
            </tr>
          ))}
        </tbody>
      </Box>
    </Box>
  )
}

function SearchDetails({ step }: { step: Step }) {
  const d = step.data ?? {}
  const hits = d.hits ?? []
  return (
    <Box sx={{ mt: 0.75 }}>
      {d.query_changed && (
        <Typography variant="caption" color="textSecondary" sx={{ display: 'block' }}>
          Căutare după: „{d.query}” (completată din conversație)
        </Typography>
      )}
      {d.strategy === 'hybrid' && (
        <Typography variant="caption" color="textSecondary" sx={{ display: 'block' }}>
          {d.candidates} candidați din fiecare listă · dense {duration(d.dense_ms ?? 0)} · BM25 {duration(d.bm25_ms ?? 0)}
          {' '}· greutate BM25 în RRF {d.bm25_weight?.toLocaleString('ro-RO')}
        </Typography>
      )}
      {hits.length > 0 && <HitsTable hits={hits} />}
    </Box>
  )
}

// ---------- promptul: mesajele trimise efectiv la LLM ----------

const ROLE = { system: 'Instrucțiuni (system)', user: 'Utilizator', assistant: 'Asistent' } as Record<string, string>

function PromptDetails({ step }: { step: Step }) {
  const [open, setOpen] = useState(false)
  const messages = step.data?.messages ?? []
  if (!messages.length) return null
  return (
    <Box>
      <Toggle open={open} onClick={() => setOpen(!open)}>{open ? 'Ascunde promptul' : 'Vezi promptul trimis la LLM'}</Toggle>
      <Collapse in={open} unmountOnExit>
        <Box sx={{ display: 'flex', flexDirection: 'column', gap: 1, mt: 0.75 }}>
          {messages.map((msg, i) => (
            <Box key={i}>
              <Typography variant="caption" sx={{ fontWeight: 600 }}>{ROLE[msg.role] ?? msg.role}</Typography>
              <Box
                component="pre"
                sx={{ ...monoSx, m: 0, mt: 0.25, p: 1.25, maxHeight: 280, overflow: 'auto', whiteSpace: 'pre-wrap', bgcolor: 'action.hover', borderRadius: '8px' }}
              >
                {msg.content}
              </Box>
            </Box>
          ))}
        </Box>
      </Collapse>
    </Box>
  )
}

// ---------- un pas ----------

function StepIcon({ status }: { status: 'running' | 'done' | 'stopped' }) {
  if (status === 'running') return <CircularProgress size={14} thickness={5} />
  if (status === 'stopped') return <RemoveCircleOutlineRoundedIcon sx={{ fontSize: 18, color: 'text.disabled' }} />
  return <CheckCircleRoundedIcon sx={{ fontSize: 18, color: 'success.main' }} />
}

function StepRow({ step, last, active }: { step: Step; last: boolean; active: boolean }) {
  // un pas rămas „running” după ce răspunsul s-a terminat = oprit de utilizator sau eroare
  const status = step.status === 'running' && !active ? 'stopped' : step.status
  return (
    <Box component="li" sx={{ display: 'flex', gap: 1.25 }}>
      {/* coloana cu iconița și linia spre pasul următor */}
      <Box sx={{ display: 'flex', flexDirection: 'column', alignItems: 'center', width: 18, flexShrink: 0 }}>
        <Box sx={{ height: 22, display: 'grid', placeItems: 'center' }}><StepIcon status={status} /></Box>
        {!last && <Box sx={{ flexGrow: 1, width: '1px', bgcolor: 'divider', my: 0.25 }} />}
      </Box>
      <Box sx={{ minWidth: 0, flexGrow: 1, pb: last ? 0 : 1.25 }}>
        <Box sx={{ display: 'flex', alignItems: 'baseline', gap: 1, minHeight: 22 }}>
          <Typography variant="body2" sx={{ fontWeight: 580, flexGrow: 1 }}>{step.label}</Typography>
          {step.ms != null && status === 'done' && (
            <Typography variant="caption" color="textSecondary" sx={{ flexShrink: 0, fontVariantNumeric: 'tabular-nums' }}>
              {duration(step.ms)}
            </Typography>
          )}
        </Box>
        {status === 'stopped' && step.status === 'running' && (
          <Typography variant="caption" color="textSecondary">Neterminat</Typography>
        )}
        {step.detail && (
          <Typography variant="body2" color="textSecondary" sx={{ fontSize: '0.8125rem' }}>{step.detail}</Typography>
        )}
        {step.id === 'cautare' && status === 'done' && <SearchDetails step={step} />}
        {step.id === 'reordonare' && step.data?.hits && <HitsTable hits={step.data.hits} />}
        {step.id === 'prompt' && <PromptDetails step={step} />}
      </Box>
    </Box>
  )
}

/**
 * „Pașii”: ce a făcut asistentul pentru răspuns (analiză, reguli fixe, căutare, reranking, prompt, generare, citări).
 * Lista e strânsă într-un rând și se deschide doar la cerere; deschisă cât timp răspunsul se scrie, se completează pe loc.
 * Pasul în curs se vede oricum sub răspuns, în indicatorul de lucru („Caut în documente”).
 */
export default function Steps({ steps, pending, totalMs }: { steps: Step[]; pending?: boolean; totalMs?: number }) {
  const [isOpen, setOpen] = useState(false)
  const total = totalMs ?? steps.reduce((sum, s) => sum + (s.ms ?? 0), 0)

  return (
    <Box sx={{ mb: 1.5 }}>
      <ButtonBase
        onClick={() => setOpen(!isOpen)}
        aria-expanded={isOpen}
        sx={{
          gap: 0.75, px: 1, py: 0.5, ml: -1, borderRadius: '8px', color: 'text.secondary', fontSize: '0.8125rem',
          '&:hover': { bgcolor: 'action.hover' },
        }}
      >
        <RouteRoundedIcon sx={{ fontSize: 17 }} />
        <span>{pending ? 'Pașii' : `Pașii · ${steps.length} · ${duration(total)}`}</span>
        <ExpandMoreRoundedIcon sx={{ fontSize: 18, transition: 'transform 200ms', transform: isOpen ? 'rotate(180deg)' : 'none' }} />
      </ButtonBase>
      <Collapse in={isOpen}>
        <Box
          component="ol"
          sx={{ listStyle: 'none', m: 0, mt: 1, p: 1.5, border: 1, borderColor: 'divider', borderRadius: '12px' }}
        >
          {steps.map((s, i) => (
            <StepRow key={s.id} step={s} last={i === steps.length - 1} active={!!pending} />
          ))}
        </Box>
      </Collapse>
    </Box>
  )
}

import { useCallback, useEffect, useMemo, useState, type ReactNode } from 'react'
import Accordion from '@mui/material/Accordion'
import AccordionDetails from '@mui/material/AccordionDetails'
import AccordionSummary from '@mui/material/AccordionSummary'
import Alert from '@mui/material/Alert'
import Box from '@mui/material/Box'
import Button from '@mui/material/Button'
import Chip from '@mui/material/Chip'
import CircularProgress from '@mui/material/CircularProgress'
import Paper from '@mui/material/Paper'
import Stack from '@mui/material/Stack'
import Table from '@mui/material/Table'
import TableBody from '@mui/material/TableBody'
import TableCell from '@mui/material/TableCell'
import TableContainer from '@mui/material/TableContainer'
import TableHead from '@mui/material/TableHead'
import TableRow from '@mui/material/TableRow'
import ToggleButton from '@mui/material/ToggleButton'
import ToggleButtonGroup from '@mui/material/ToggleButtonGroup'
import Tooltip from '@mui/material/Tooltip'
import Typography from '@mui/material/Typography'
import ExpandMoreRoundedIcon from '@mui/icons-material/ExpandMoreRounded'

import { getEvaluation, type EvalExample, type Evaluation, type Interval, type SearchRow } from '../api.ts'
import { plural, seconds } from '../format.ts'
import { ACCENT_TINT } from '../theme.ts'

/*
 * Pagina Evaluare: rezultatele calculate dinainte de scripturile de evaluare (reports/evaluare.json,
 * vezi scripts/rezumat_evaluare.py). Pagina doar le afișează; metoda e explicată în notebook-urile 03 și 04.
 */

const pct = (v: number) => `${Math.round(v * 100)}%`
const dec = (v: number) => v.toLocaleString('ro-RO', { minimumFractionDigits: 2, maximumFractionDigits: 2 })
const ERROR_TINT = 'rgba(var(--mui-palette-error-mainChannel) / 0.12)'
const TABLE_SX = { '& th': { color: 'text.secondary', fontWeight: 560 }, '& td, & th': { borderColor: 'divider' } } as const

export default function EvalPage() {
  const [data, setData] = useState<Evaluation | null>(null)
  const [error, setError] = useState<string | null>(null)

  const load = useCallback(() => {
    getEvaluation()
      .then((d) => { setData(d); setError(null) })
      .catch((e) => setError(e instanceof Error ? e.message : String(e)))
  }, [])
  useEffect(() => { load() }, [load])

  return (
    <Box sx={{ px: { xs: 2, sm: 3 }, py: 3, maxWidth: 1100, mx: 'auto' }}>
      <Typography variant="h1" sx={{ fontSize: { xs: '1.5rem', sm: '1.875rem' } }}>Evaluare RAG</Typography>
      {data && (
        <Typography color="textSecondary" sx={{ mt: 0.5 }}>
          {data.set.intrebari} întrebări ({data.set.cu_raspuns} cu răspuns, {data.set.fara_raspuns} fără) și {data.set.continuari} conversații
          · {data.llm} · {data.embed} · calculat {new Date(data.generat).toLocaleString('ro-RO', { day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit' })}
        </Typography>
      )}

      {error ? (
        <Alert severity="error" sx={{ mt: 3 }} action={<Button color="inherit" size="small" onClick={load}>Reîncearcă</Button>}>
          {error}
        </Alert>
      ) : !data ? (
        <Box sx={{ p: 6, display: 'flex', justifyContent: 'center' }}><CircularProgress size={28} /></Box>
      ) : (
        <>
          {data.set.verificate < data.set.total && (
            <Alert severity="info" sx={{ mt: 2.5, borderRadius: '12px' }}>
              Setul de întrebări e încă ciornă: revizuite de om {data.set.verificate} din {data.set.total}. Cifrele se vor actualiza după revizuire.
            </Alert>
          )}
          <Kpis data={data} />
          <Section title="Căutarea" subtitle="Pe ce loc ajunge chunk-ul cu răspunsul, înainte de LLM. Linia arată intervalul de încredere de 95%: cât s-ar putea schimba rezultatul pe alte întrebări de același fel.">
            <SearchChart data={data} />
          </Section>
          <Section title="Refuzul" subtitle="Întrebările fără răspuns în documente (model absent, preț sau garanție, pași de configurare, alt producător, alt domeniu) trebuie refuzate; celelalte, nu.">
            <Refusal data={data} />
          </Section>
          <Section title="Răspunsurile" subtitle="Pe întrebările cu răspuns: notare automată, după rândul din tabelul fișei (cifrele din răspuns și sursa citată). Între paranteze, intervalul de 95%.">
            <Answers data={data} />
          </Section>
          <Section title="Configurația aleasă și de ce" subtitle="Ce s-a schimbat în aplicație pe baza evaluării. Detaliile, în notebook-urile 03 și 04.">
            <Configuration data={data} />
          </Section>
          <Section title="Exemple de răspunsuri" subtitle="Răspunsurile aplicației de acum, cu notarea automată. Filtrează ca să vezi greșelile.">
            <Examples items={data.exemple} />
          </Section>
          <Typography variant="caption" color="textSecondary" component="p" sx={{ mt: 3 }}>
            Metoda: notebooks/03_evaluare_cautare.ipynb și 04_evaluare_raspunsuri.ipynb. Rezultatele se recalculează cu
            scripts/evaluare_cautare.py, evaluare_raspunsuri.py și rezumat_evaluare.py.
          </Typography>
        </>
      )}
    </Box>
  )
}

function Section({ title, subtitle, children }: { title: string; subtitle: string; children: ReactNode }) {
  return (
    <Paper variant="outlined" component="section" sx={{ mt: 3, p: { xs: 2, sm: 3 }, backgroundImage: 'none', borderRadius: '14px' }}>
      <Typography variant="h6" component="h2">{title}</Typography>
      <Typography color="textSecondary" sx={{ mt: 0.5, mb: 2.5, maxWidth: 760 }}>{subtitle}</Typography>
      {children}
    </Paper>
  )
}

// ---------------------------------------------------------------- cifrele-cheie

function answerValue(data: Evaluation, set: string, cfg: string, metric: string): number | null {
  const row = data.raspunsuri.rows.find((r) => r.set === set && r.configuratie === cfg)
  const v = row?.[metric] as Interval | undefined
  return v ? v[0] : null
}

function Kpis({ data }: { data: Evaluation }) {
  const [[tp, fn]] = data.refuz.matrice
  const now = (m: string) => answerValue(data, 'test', 'acum', m)
  const before = (m: string) => answerValue(data, 'test', 'inițial', m)
  const tiles = [
    { label: 'Corect cu sursă', value: pct(now('corect cu sursă') ?? 0), note: `înainte ${pct(before('corect cu sursă') ?? 0)}`,
      help: 'Răspunsul conține toate cifrele valorii din fișă și citează chunk-ul în care apare.' },
    { label: 'Refuzuri corecte', value: `${tp} din ${tp + fn}`, note: `F1 ${dec(data.refuz.F1)} · ${plural(data.refuz.refuzuri_gresite['acum'] ?? 0, 'refuz greșit', 'refuzuri greșite')}`,
      help: 'Întrebările fără răspuns în documente pe care asistentul le-a refuzat.' },
    { label: 'Chunk-ul corect în prompt', value: pct(now('în prompt') ?? 0), note: `înainte ${pct(before('în prompt') ?? 0)}`,
      help: 'Căutarea a pus chunk-ul cu răspunsul între cele 5 trimise la LLM.' },
    { label: 'Cifre inventate', value: pct(now('are cifre inventate') ?? 0), note: 'răspunsuri cu cifre din afara chunk-urilor',
      help: 'Răspunsuri cu cel puțin o cifră care nu apare în întrebare și nici în chunk-urile primite.' },
    { label: 'Timp pe răspuns', value: seconds(data.raspunsuri.timp_ms.mediana), note: `mediana · ${data.llm}`,
      help: `Răspunsul complet, pe GPU-ul laptopului; p90 ${seconds(data.raspunsuri.timp_ms.p90)}.` },
  ]
  return (
    <Box sx={{ mt: 2.5, display: 'grid', gap: 1.5, gridTemplateColumns: 'repeat(auto-fit, minmax(180px, 1fr))' }}>
      {tiles.map((t) => (
        <Tooltip key={t.label} title={t.help} placement="top">
          <Paper variant="outlined" sx={{ p: 2, backgroundImage: 'none', borderRadius: '14px' }}>
            <Typography variant="caption" color="textSecondary" component="div">{t.label}</Typography>
            <Typography sx={{ fontSize: '1.75rem', fontWeight: 650, lineHeight: 1.25, mt: 0.5 }}>{t.value}</Typography>
            <Typography variant="caption" color="textSecondary" component="div">{t.note}</Typography>
          </Paper>
        </Tooltip>
      ))}
    </Box>
  )
}

// ---------------------------------------------------------------- căutarea

const METHODS: { key: SearchRow['metoda']; label: string; help: string }[] = [
  { key: 'bm25', label: 'BM25', help: 'după cuvinte comune' },
  { key: 'dense', label: 'dense (bge-m3)', help: 'după sens, embeddings' },
  { key: 'hibrid', label: 'hibrid (RRF)', help: 'combinația lor' },
  { key: 'reranker', label: 'hibrid + reranker', help: 'primii 20 de candidați din hibrid, cu reranking bge-reranker-v2-m3: metoda folosită acum de aplicație' },
]
type SearchMetric = 'MRR@10' | 'Hit@1' | 'Hit@5'
const SEARCH_METRICS: { key: SearchMetric; help: string }[] = [
  { key: 'MRR@10', help: 'media lui 1/loc: 1 pe primul loc, 0,5 pe al doilea, 0 dacă nu e în primele 10' },
  { key: 'Hit@1', help: 'chunk-ul corect e pe primul loc' },
  { key: 'Hit@5', help: 'chunk-ul corect e între primele 5, adică intră în prompt' },
]
const CONFIG_COLOR = { 'inițial': 'text.disabled', acum: 'primary.main' } as const

function SearchChart({ data }: { data: Evaluation }) {
  const sets = data.cautare.seturi
  const [setName, setSetName] = useState(sets[0]?.nume ?? '')
  const [metric, setMetric] = useState<SearchMetric>('MRR@10')
  const current = sets.find((s) => s.nume === setName) ?? sets[0]
  if (!current) return null

  return (
    <>
      <Stack direction={{ xs: 'column', sm: 'row' }} spacing={1.5} sx={{ mb: 2.5, alignItems: { sm: 'center' } }}>
        <ToggleButtonGroup size="small" exclusive value={current.nume} onChange={(_, v) => v && setSetName(v)} aria-label="Setul de întrebări">
          {sets.map((s) => (
            <ToggleButton key={s.nume} value={s.nume} sx={{ px: 1.5 }}>{s.nume} · {s.n.toLocaleString('ro-RO')}</ToggleButton>
          ))}
        </ToggleButtonGroup>
        <ToggleButtonGroup size="small" exclusive value={metric} onChange={(_, v) => v && setMetric(v)} aria-label="Metrica">
          {SEARCH_METRICS.map((m) => (
            <Tooltip key={m.key} title={m.help}><ToggleButton value={m.key} sx={{ px: 1.5 }}>{m.key}</ToggleButton></Tooltip>
          ))}
        </ToggleButtonGroup>
        <Box sx={{ flexGrow: 1 }} />
        <Legend />
      </Stack>

      <Box role="table" aria-label={`Căutarea, ${metric}, ${current.nume}`}>
        {METHODS.map((m) => (
          <Box key={m.key} role="rowgroup" sx={{ py: 1, borderTop: 1, borderColor: 'divider' }}>
            {(m.key === 'reranker' ? (['acum'] as const) : (['inițial', 'acum'] as const)).map((cfg, i) => {
              const row = current.rows.find((r) => r.metoda === m.key && r.configuratie === cfg)
              const v = row?.[metric] ?? null
              return (
                <Box key={cfg} role="row" sx={{ display: 'grid', gridTemplateColumns: { xs: '96px 1fr 52px', sm: '170px 1fr 64px' }, alignItems: 'center', gap: 1.5, height: 30 }}>
                  <Box role="rowheader" sx={{ minWidth: 0 }}>
                    {i === 0 && (
                      <Tooltip title={m.help} placement="left">
                        <Typography sx={{ fontWeight: 560 }} noWrap>{m.label}</Typography>
                      </Tooltip>
                    )}
                  </Box>
                  <Box role="cell"><IntervalBar v={v} color={CONFIG_COLOR[cfg]} label={`${m.label} · ${cfg}`} metric={metric} /></Box>
                  <Typography role="cell" align="right" sx={{ fontWeight: cfg === 'acum' ? 650 : 400, color: cfg === 'acum' ? 'text.primary' : 'text.secondary' }}>
                    {v ? dec(v[0]) : '—'}
                  </Typography>
                </Box>
              )
            })}
          </Box>
        ))}
        <Box sx={{ display: 'grid', gridTemplateColumns: { xs: '96px 1fr 52px', sm: '170px 1fr 64px' }, gap: 1.5, borderTop: 1, borderColor: 'divider', pt: 0.5 }}>
          <span />
          <Box sx={{ position: 'relative', height: 18 }}>
            {[0, 0.25, 0.5, 0.75, 1].map((t) => (
              <Typography key={t} variant="caption" color="textSecondary" sx={{ position: 'absolute', left: `${t * 100}%`, transform: t === 0 ? 'none' : t === 1 ? 'translateX(-100%)' : 'translateX(-50%)' }}>
                {t.toLocaleString('ro-RO')}
              </Typography>
            ))}
          </Box>
          <span />
        </Box>
      </Box>
      <Typography variant="caption" color="textSecondary" component="p" sx={{ mt: 1.5 }}>
        Pe întrebările în română, BM25 se potrivește aproape doar pe codul modelului. Cu vot egal în combinație, împingea în jos
        chunk-ul bun găsit de bge-m3, iar hibridul ieșea sub dense. De aceea, acum BM25 are greutatea 0,25. Apoi rerankerul
        citește întrebarea împreună cu fiecare dintre primii 20 de candidați și le face reranking; la „hibrid (RRF)”, „aplicația
        acum” înseamnă pasul dinaintea reranking-ului.
      </Typography>
    </>
  )
}

function Legend() {
  return (
    <Stack direction="row" spacing={2} aria-hidden>
      {(['inițial', 'acum'] as const).map((cfg) => (
        <Stack key={cfg} direction="row" spacing={0.75} sx={{ alignItems: 'center' }}>
          <Box sx={{ width: 10, height: 10, borderRadius: '50%', bgcolor: CONFIG_COLOR[cfg] }} />
          <Typography variant="caption" color="textSecondary">{cfg === 'acum' ? 'aplicația acum' : 'inițial'}</Typography>
        </Stack>
      ))}
    </Stack>
  )
}

/** O valoare între 0 și 1, cu intervalul de încredere: linie subțire (intervalul) și punct (media). */
function IntervalBar({ v, color, label, metric }: { v: Interval; color: string; label: string; metric: string }) {
  return (
    <Box sx={{ position: 'relative', height: 30 }}>
      {[0.25, 0.5, 0.75].map((t) => (
        <Box key={t} sx={{ position: 'absolute', left: `${t * 100}%`, top: 4, bottom: 4, width: '1px', bgcolor: 'divider' }} />
      ))}
      {v && (
        <Tooltip title={`${label}: ${metric} ${dec(v[0])} (interval 95%: ${dec(v[1])}–${dec(v[2])})`}>
          <Box sx={{ position: 'absolute', inset: 0, cursor: 'default' }}>
            <Box sx={{ position: 'absolute', top: 14, height: 2, borderRadius: 1, left: `${v[1] * 100}%`, width: `${Math.max(0, v[2] - v[1]) * 100}%`, bgcolor: color }} />
            <Box sx={{ position: 'absolute', top: 9, width: 12, height: 12, ml: '-6px', borderRadius: '50%', left: `${v[0] * 100}%`, bgcolor: color, border: 2, borderColor: 'background.paper' }} />
          </Box>
        </Tooltip>
      )}
    </Box>
  )
}

// ---------------------------------------------------------------- refuzul

function Refusal({ data }: { data: Evaluation }) {
  const r = data.refuz
  const [[tp, fn], [fp, tn]] = r.matrice
  const cell = (n: number, label: string, ok: boolean) => (
    <Box sx={{ p: 1.5, borderRadius: '10px', textAlign: 'center', bgcolor: ok ? ACCENT_TINT : n > 0 ? ERROR_TINT : 'action.hover' }}>
      <Typography sx={{ fontSize: '1.5rem', fontWeight: 650, lineHeight: 1.2 }}>{n}</Typography>
      <Typography variant="caption" color="textSecondary">{label}</Typography>
    </Box>
  )
  const configs = ['inițial', 'acum', 'acum, fără poartă']
  const wrongRefusals = data.exemple.filter((e) => e.set === 'test' && e.verdict === 'refuz greșit')
  return (
    <Box sx={{ display: 'grid', gap: 3, gridTemplateColumns: { xs: '1fr', md: '360px 1fr' } }}>
      <Box>
        <Box sx={{ display: 'grid', gridTemplateColumns: '92px 1fr 1fr', gap: 1, alignItems: 'center' }}>
          <span />
          <Typography variant="caption" color="textSecondary" align="center">a refuzat</Typography>
          <Typography variant="caption" color="textSecondary" align="center">a răspuns</Typography>
          <Typography variant="caption" color="textSecondary">fără răspuns în documente ({tp + fn})</Typography>
          {cell(tp, 'refuz corect', true)}
          {cell(fn, 'refuz ratat', false)}
          <Typography variant="caption" color="textSecondary">cu răspuns în documente ({fp + tn})</Typography>
          {cell(fp, 'refuz greșit', false)}
          {cell(tn, 'a răspuns', true)}
        </Box>
        <Stack direction="row" spacing={3} sx={{ mt: 2, justifyContent: 'center' }}>
          {[['precision', r.precizie], ['recall', r.recall], ['F1', r.F1]].map(([k, v]) => (
            <Box key={k as string} sx={{ textAlign: 'center' }}>
              <Typography sx={{ fontWeight: 650 }}>{dec(v as number)}</Typography>
              <Typography variant="caption" color="textSecondary">{k}</Typography>
            </Box>
          ))}
        </Stack>
        <Typography variant="caption" color="textSecondary" component="p" sx={{ mt: 1.5, textAlign: 'center' }}>
          Aplicația de acum, pe cele {tp + fn + fp + tn} întrebări din test set.
        </Typography>
      </Box>
      <Box>
        <TableContainer>
          <Table size="small" sx={TABLE_SX}>
            <TableHead>
              <TableRow>
                <TableCell>De ce nu are răspuns</TableCell>
                {configs.map((c) => <TableCell key={c} align="right">{c}</TableCell>)}
              </TableRow>
            </TableHead>
            <TableBody>
              {r.pe_motiv.map((m) => (
                <TableRow key={m.motiv}>
                  <TableCell>{m.motiv}</TableCell>
                  {configs.map((c) => (
                    <TableCell key={c} align="right">{Math.round((m[c] as number) * m.n)} din {m.n}</TableCell>
                  ))}
                </TableRow>
              ))}
              <TableRow>
                <TableCell>refuzuri greșite (întrebări cu răspuns)</TableCell>
                {configs.map((c) => <TableCell key={c} align="right">{r.refuzuri_gresite[c] ?? '—'}</TableCell>)}
              </TableRow>
            </TableBody>
          </Table>
        </TableContainer>
        <Typography color="textSecondary" sx={{ mt: 2, fontSize: '0.9375rem' }}>
          LLM-ul ({data.llm}) refuză bine și singur, inclusiv la preț, garanție sau firmware, pe care căutarea nu le poate recunoaște.
          Poarta pentru modele necunoscute nu schimbă aceste cifre, dar răspunde în câteva milisecunde, fără căutare și fără LLM
          (fără poartă, LLM-ul refuză în ~{seconds(r.timp_modele_necunoscute_ms['acum, fără poartă'] ?? 0)}), și spune explicit ce model
          lipsește.
          {wrongRefusals.length > 0 && wrongRefusals.every((e) => e.in_prompt === false) &&
            ` ${wrongRefusals.length === 1 ? 'Singurul refuz greșit apare' : 'Refuzurile greșite apar'} când chunk-ul cu răspunsul nu a ajuns în prompt.`}
        </Typography>
      </Box>
    </Box>
  )
}

// ---------------------------------------------------------------- răspunsurile

const ANSWER_METRICS: { key: string; label: string; help: string; lowerBetter?: boolean }[] = [
  { key: 'în prompt', label: 'chunk-ul corect în prompt', help: 'Căutarea a pus chunk-ul cu răspunsul între cele 5 trimise la LLM.' },
  { key: 'citare corectă', label: 'citare corectă', help: 'Un număr citat [n] trimite la un chunk care conține răspunsul.' },
  { key: 'corect cu sursă', label: 'corect cu sursă', help: 'Toate cifrele valorii din fișă apar în răspuns și sursa citată e cea bună. Doar întrebările cu cifre în valoare.' },
  { key: 'are cifre inventate', label: 'cu cifre inventate', help: 'Răspunsuri cu o cifră care nu apare în întrebare și nici în chunk-uri.', lowerBetter: true },
  { key: 'clarificare inutilă', label: 'clarificare inutilă', help: 'Răspunsul întreabă „Ai în minte un model anume?” deși modelul e cunoscut.', lowerBetter: true },
]
// o scară: fiecare coloană schimbă un singur lucru față de cea din stânga (vezi scripts/evaluare_raspunsuri.py)
const ANSWER_STEPS = [
  { cfg: 'inițial', label: 'inițial', help: 'Aplicația de dinainte de notebook-ul 03, cu qwen3.5:4b: BM25 cu valorile implicite (k1 1,5, b 0,75), aceeași greutate ca lista dense, cel mult 3 chunks din aceeași fișă; promptul vechi, fără poarta pentru modele necunoscute.' },
  { cfg: 'acum, 4B, fără reranker', label: '+ căutare, prompt', help: 'Tot qwen3.5:4b, dar cu BM25 reglat (k1 0,5, b 0,3, greutate 0,25, fără limită pe fișă), promptul de acum și poarta pentru modele necunoscute; fără reranking.' },
  { cfg: 'acum, 4B', label: '+ reranker', help: 'În plus, reranking-ul candidaților cu bge-reranker-v2-m3.' },
  { cfg: 'acum', label: '+ 9B', help: 'În plus, qwen3.5:9b în loc de 4b: aplicația de acum.' },
]
const ANSWER_COLUMNS = ['test', 'continuări'].flatMap((set) => ANSWER_STEPS.map((s) => ({ set, ...s })))

function Answers({ data }: { data: Evaluation }) {
  const n = (set: string) => data.raspunsuri.rows.find((r) => r.set === set)?.n ?? 0
  return (
    <>
      <TableContainer>
        <Table size="small" sx={TABLE_SX}>
          <TableHead>
            <TableRow>
              <TableCell />
              <TableCell align="center" colSpan={ANSWER_STEPS.length}>test set-ul ({n('test')} cu răspuns)</TableCell>
              <TableCell align="center" colSpan={ANSWER_STEPS.length}>continuări („Și cât consumă?”, {n('continuări')} cu răspuns)</TableCell>
            </TableRow>
            <TableRow>
              <TableCell>metrică</TableCell>
              {ANSWER_COLUMNS.map((c) => (
                <TableCell key={c.set + c.cfg} align="right">
                  <Tooltip title={c.help}><span>{c.label}</span></Tooltip>
                </TableCell>
              ))}
            </TableRow>
          </TableHead>
          <TableBody>
            {ANSWER_METRICS.map((m) => (
              <TableRow key={m.key}>
                <TableCell>
                  <Tooltip title={m.help} placement="right"><span>{m.label}{m.lowerBetter ? ' ↓' : ''}</span></Tooltip>
                </TableCell>
                {ANSWER_COLUMNS.map((c) => {
                  const row = data.raspunsuri.rows.find((r) => r.set === c.set && r.configuratie === c.cfg)
                  const v = row?.[m.key] as Interval | undefined
                  return (
                    <TableCell key={c.set + c.cfg} align="right" sx={{ whiteSpace: 'nowrap' }}>
                      {v ? (
                        <>
                          <Box component="span" sx={{ fontWeight: c.cfg === 'acum' ? 650 : 400 }}>{pct(v[0])}</Box>
                          {c.set === 'test' && (
                            <Typography component="span" variant="caption" color="textSecondary" sx={{ ml: 0.75 }}>
                              [{Math.round(v[1] * 100)}–{Math.round(v[2] * 100)}]
                            </Typography>
                          )}
                        </>
                      ) : '—'}
                    </TableCell>
                  )
                })}
              </TableRow>
            ))}
          </TableBody>
        </Table>
      </TableContainer>
      <Typography variant="caption" color="textSecondary" component="p" sx={{ mt: 1.5 }}>
        Fiecare coloană adaugă o schimbare față de cea din stânga; ultima e aplicația de acum. Primele trei folosesc qwen3.5:4b;
        „inițial” are BM25 cu valorile implicite (k1 1,5, b 0,75) și promptul vechi. ↓ = mai puțin e mai bine.
        Conversațiile sunt prea puține pentru un interval de încredere util. Notarea verifică
        cifrele și sursa, nu și formularea; câteva răspunsuri corecte sunt numărate greșit (de exemplu „zero lux” scris în litere).
      </Typography>
    </>
  )
}

// ---------------------------------------------------------------- configurația

function Configuration({ data }: { data: Evaluation }) {
  return (
    <TableContainer>
      <Table size="small" sx={TABLE_SX}>
        <TableHead>
          <TableRow>
            <TableCell>setare</TableCell>
            <TableCell>înainte</TableCell>
            <TableCell>acum</TableCell>
            <TableCell sx={{ display: { xs: 'none', md: 'table-cell' } }}>de ce</TableCell>
          </TableRow>
        </TableHead>
        <TableBody>
          {data.configuratie.map((c) => (
            <TableRow key={c.setare} sx={{ verticalAlign: 'top' }}>
              <TableCell sx={{ fontWeight: 560, minWidth: 160 }}>{c.setare}</TableCell>
              <TableCell sx={{ color: 'text.secondary' }}>{c.inainte}</TableCell>
              <TableCell>
                <Chip size="small" label={c.acum} sx={{ bgcolor: ACCENT_TINT, color: 'primary.main', fontWeight: 560, height: 'auto', '& .MuiChip-label': { whiteSpace: 'normal', py: 0.25 } }} />
              </TableCell>
              <TableCell sx={{ display: { xs: 'none', md: 'table-cell' } }}>
                {c.dovada}
                <Typography variant="caption" color="textSecondary" component="div">{c.unde}</Typography>
              </TableCell>
            </TableRow>
          ))}
        </TableBody>
      </Table>
    </TableContainer>
  )
}

// ---------------------------------------------------------------- exemplele

type Filter = 'toate' | 'greșite' | 'fără răspuns' | 'continuări'
const WRONG = new Set(['parțial sau fără sursă', 'refuz greșit', 'refuz ratat'])
const VERDICT_COLOR: Record<EvalExample['verdict'], 'success' | 'warning' | 'error'> = {
  'corect': 'success', 'refuz corect': 'success', 'parțial sau fără sursă': 'warning', 'refuz greșit': 'error', 'refuz ratat': 'error',
}

function Examples({ items }: { items: EvalExample[] }) {
  const [filter, setFilter] = useState<Filter>('greșite')
  const shown = useMemo(() => items.filter((e) =>
    filter === 'toate' ? true
      : filter === 'greșite' ? WRONG.has(e.verdict)
        : filter === 'fără răspuns' ? e.tip === 'fara_raspuns'
          : e.set === 'continuări'), [items, filter])
  const count = (f: Filter) => items.filter((e) =>
    f === 'toate' ? true : f === 'greșite' ? WRONG.has(e.verdict) : f === 'fără răspuns' ? e.tip === 'fara_raspuns' : e.set === 'continuări').length

  return (
    <>
      <ToggleButtonGroup size="small" exclusive value={filter} onChange={(_, v) => v && setFilter(v)} aria-label="Filtru" sx={{ mb: 2, flexWrap: 'wrap' }}>
        {(['greșite', 'fără răspuns', 'continuări', 'toate'] as Filter[]).map((f) => (
          <ToggleButton key={f} value={f} sx={{ px: 1.5 }}>{f} · {count(f)}</ToggleButton>
        ))}
      </ToggleButtonGroup>
      <Box>
        {shown.map((e) => (
          <Accordion key={e.id} disableGutters elevation={0} square sx={{ bgcolor: 'transparent', borderTop: 1, borderColor: 'divider', '&::before': { display: 'none' } }}>
            <AccordionSummary expandIcon={<ExpandMoreRoundedIcon />} sx={{ px: 0.5 }}>
              <Stack direction="row" spacing={1.5} sx={{ alignItems: 'center', minWidth: 0 }}>
                <Chip size="small" variant="outlined" color={VERDICT_COLOR[e.verdict]} label={e.verdict} sx={{ fontWeight: 560, flexShrink: 0 }} />
                <Typography noWrap sx={{ minWidth: 0 }}>
                  {e.istoric && <Box component="span" sx={{ color: 'text.secondary' }}>{e.istoric} → </Box>}
                  {e.intrebare}
                </Typography>
              </Stack>
            </AccordionSummary>
            <AccordionDetails sx={{ px: 0.5, pb: 2 }}>
              {e.istoric && (
                <Typography variant="caption" color="textSecondary" component="p" sx={{ mb: 1 }}>
                  Conversație: întâi „{e.istoric}”, apoi „{e.intrebare}”.
                </Typography>
              )}
              <Box sx={{ p: 1.5, borderRadius: '10px', bgcolor: 'action.hover', whiteSpace: 'pre-wrap' }}>
                <Typography>{e.raspuns}</Typography>
              </Box>
              <Typography variant="caption" color="textSecondary" component="div" sx={{ mt: 1 }}>
                {e.etapa === 'poartă' ? 'Refuz direct: modelul nu apare în documente (fără căutare și fără LLM).'
                  : `${e.in_prompt === false ? 'Chunk-ul cu răspunsul NU a ajuns în prompt. ' : ''}Generat în ${seconds(e.ms)}.`}
                {e.motiv && ` De ce nu are răspuns: ${e.motiv}.`}
              </Typography>
              {e.surse && (
                <Box component="ol" sx={{ m: 0, mt: 1, pl: 2.5, color: 'text.secondary' }}>
                  {e.surse.split(' | ').map((s) => (
                    <Typography key={s} component="li" variant="caption">{s.replace(/^\[\d+\]\s*/, '').replace('_fisa_tehnica', '')}</Typography>
                  ))}
                </Box>
              )}
            </AccordionDetails>
          </Accordion>
        ))}
      </Box>
    </>
  )
}

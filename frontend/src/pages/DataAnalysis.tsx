import { useCallback, useEffect, useState, type ReactNode } from 'react'
import Alert from '@mui/material/Alert'
import Box from '@mui/material/Box'
import Button from '@mui/material/Button'
import CircularProgress from '@mui/material/CircularProgress'
import Paper from '@mui/material/Paper'
import Stack from '@mui/material/Stack'
import Table from '@mui/material/Table'
import TableBody from '@mui/material/TableBody'
import TableCell from '@mui/material/TableCell'
import TableContainer from '@mui/material/TableContainer'
import TableHead from '@mui/material/TableHead'
import TableRow from '@mui/material/TableRow'
import Tooltip from '@mui/material/Tooltip'
import Typography from '@mui/material/Typography'
import WarningAmberRoundedIcon from '@mui/icons-material/WarningAmberRounded'

import { getDocumentStats, type DataStats } from '../api.ts'
import { plural } from '../format.ts'

/*
 * Analiza datelor (EDA) de pe pagina Date. Backend-ul o calculează din baza de date (backend/app/eda.py,
 * GET /api/documents/stats), deci se schimbă când adaugi sau ștergi documente. Textele de sub grafice sunt
 * construite din cifre, nu scrise de mână. Metoda, pe larg: notebooks/05_clasificator.ipynb, secțiunea 2.
 *
 * Culori: o singură nuanță (accentul aplicației). Categoriile nu primesc culori proprii: harta PCA e împărțită
 * în câte un grafic pe categorie, pentru că patru nuanțe într-un nor de puncte nu se deosebesc sigur.
 */

const num = (v: number) => v.toLocaleString('ro-RO')
const dec = (v: number, d = 1) => v.toLocaleString('ro-RO', { minimumFractionDigits: d, maximumFractionDigits: d })
const pct = (v: number, d = 0) => `${(v * 100).toLocaleString('ro-RO', { maximumFractionDigits: d })}%`
const list = (items: string[]) => items.length <= 1 ? items.join('') : `${items.slice(0, -1).join(', ')} și ${items[items.length - 1]}`
const quoted = (items: string[]) => list(items.map((i) => `„${i}”`))
/** Lățimea (px) unei coloane de etichete, după cel mai lung text. */
const labelWidth = (labels: string[], perChar = 7) => Math.min(200, Math.max(70, ...labels.map((l) => l.length * perChar)) + 12)

const TABLE_SX = { '& th': { color: 'text.secondary', fontWeight: 560 }, '& td, & th': { borderColor: 'divider' } } as const
const MAIN = 'var(--mui-palette-primary-main)'
const MUTED = 'var(--mui-palette-text-secondary)'
const FAINT = 'var(--mui-palette-text-disabled)'
const GRID = 'var(--mui-palette-divider)'
const INK = 'var(--mui-palette-text-primary)'
/** Accentul cu transparență: treptele unei scale secvențiale cu o singură nuanță. */
const tint = (a: number) => `rgba(var(--mui-palette-primary-mainChannel) / ${a})`

export default function DataAnalysis({ refresh }: { refresh: unknown }) {
  const [data, setData] = useState<DataStats | null>(null)
  const [error, setError] = useState<string | null>(null)

  const load = useCallback(() => {
    getDocumentStats()
      .then((d) => { setData(d); setError(null) })
      .catch((e) => setError(e instanceof Error ? e.message : String(e)))
  }, [])
  // `refresh` = lista de documente: după o adăugare sau o ștergere, analiza se cere din nou
  useEffect(() => { load() }, [load, refresh])

  return (
    <Box component="section" aria-labelledby="eda-title" sx={{ mt: 5 }}>
      <Typography id="eda-title" variant="h1" component="h2" sx={{ fontSize: { xs: '1.375rem', sm: '1.5rem' } }}>Analiza datelor</Typography>
      <Typography color="textSecondary" sx={{ mt: 0.5, maxWidth: 820 }}>
        Ce conțin documentele și chunk-urile din care învață clasificatorul și în care caută asistentul. Calculată din baza de
        date: se actualizează când adaugi sau ștergi documente.
      </Typography>

      {error ? (
        <Alert severity="error" sx={{ mt: 3 }} action={<Button color="inherit" size="small" onClick={load}>Reîncearcă</Button>}>
          Nu am putut calcula analiza: {error}
        </Alert>
      ) : !data ? (
        <Box sx={{ p: 6, display: 'flex', justifyContent: 'center' }}><CircularProgress size={28} /></Box>
      ) : data.bucati === 0 ? (
        <Typography color="textSecondary" sx={{ mt: 3 }}>Nu există încă chunks de analizat.</Typography>
      ) : (
        <>
          <Kpis d={data} />
          <Section title="Categoriile" subtitle="Categoria fiecărui document e eticheta pe care o învață clasificatorul. Familia de produs (codul de model fără variantă, ex. NVR54) e grupul după care împărțim datele la validare.">
            <Categories d={data} />
          </Section>
          <Section title="Missing values și calitatea extragerii" subtitle="Câmpurile goale din documente și chunks, apoi cât din textul fiecărui PDF a ajuns în baza de date.">
            <Missing d={data} />
          </Section>
          <Section title="Lungimea chunk-urilor" subtitle="Câte cuvinte are un chunk: toate chunk-urile, apoi pe categorie (cutia = jumătatea din mijloc, linia groasă = mediana, mustățile = minim și maxim).">
            <Lengths d={data} />
          </Section>
          <Section title="Din ce e făcut un chunk" subtitle="Tabel (cel puțin 80% din rânduri sunt rânduri de tabel), text curgător sau un amestec al celor două.">
            <Composition d={data} />
          </Section>
          <Section title="Specificațiile din fișe: „missing values” ale fișelor" subtitle="Ce parte din fișele fiecărei categorii au o anumită etichetă în tabele. Rândurile: cele mai frecvente etichete din fiecare categorie.">
            <Labels d={data} />
          </Section>
          <Section title="Cuvintele specifice fiecărei categorii" subtitle="Cuvintele cele mai legate de o categorie, după scorul chi² pe TF-IDF (textul chunk-urilor, fără cuvintele de legătură din engleză). Doar cuvintele mai dese în categorie decât în rest.">
            <Words d={data} />
          </Section>
          {data.pca && (
            <Section title="Chunk-urile în spațiul embeddings" subtitle="Fiecare chunk are un embedding bge-m3 de 1.024 de numere. PCA îl proiectează pe cele două direcții pe care embeddings variază cel mai mult. Câte un grafic pe categorie; restul chunk-urilor, în gri.">
              <Pca d={data} pca={data.pca} />
            </Section>
          )}
          <Typography variant="caption" color="textSecondary" component="p" sx={{ mt: 3 }}>
            Calculată de backend/app/eda.py din baza de date. Metoda și comentariile pe larg: notebooks/05_clasificator.ipynb, secțiunea 2
            (notebook-ul proiectează embeddings doar ale textului, aici sunt cele din căutare, cu titlu și secțiune).
          </Typography>
        </>
      )}
    </Box>
  )
}

function Section({ title, subtitle, children }: { title: string; subtitle: string; children: ReactNode }) {
  return (
    <Paper variant="outlined" component="section" sx={{ mt: 3, p: { xs: 2, sm: 3 }, backgroundImage: 'none', borderRadius: '14px' }}>
      <Typography variant="h6" component="h3">{title}</Typography>
      <Typography color="textSecondary" sx={{ mt: 0.5, mb: 2.5, maxWidth: 760 }}>{subtitle}</Typography>
      {children}
    </Paper>
  )
}

function Note({ children }: { children: ReactNode }) {
  return <Typography color="textSecondary" sx={{ mt: 2, maxWidth: 820 }}>{children}</Typography>
}

// ---------------------------------------------------------------- cifrele-cheie

function Kpis({ d }: { d: DataStats }) {
  const languages = Object.entries(d.limbi).map(([l, n]) => `${num(n)} ${l}`).join(', ')
  const missing = d.lipsa.reduce((s, r) => s + r.lipsa, 0)
  const q = d.calitate
  const tiles = [
    { label: 'Documente', value: num(d.documente), note: `limba: ${languages}`,
      help: 'Documentele din baza de cunoștințe. Limba e detectată automat la ingestie.' },
    { label: 'Chunks', value: num(d.bucati), note: `${dec(d.bucati / d.documente)} pe document`,
      help: 'Chunk-urile sunt exemplele din care învață clasificatorul și unitățile în care caută asistentul.' },
    { label: 'Cuvinte pe chunk', value: num(d.cuvinte_mediana), note: `mediana · limita ${d.max_cuvinte}`,
      help: `${num(d.cuvinte)} de cuvinte în total. Chunk-urile se taie după structura fișei (un tabel, o secțiune), până la ${d.max_cuvinte} de cuvinte.` },
    { label: 'Missing values', value: num(missing), note: `în ${d.lipsa.length} câmpuri verificate`,
      help: 'Metadate goale, PDF-uri fără scor de extragere, pagini fără text, chunks fără embedding sau fără secțiune.' },
    { label: 'Extragerea PDF', value: q.mediana == null ? '–' : pct(q.mediana, 1), note: `mediana · ${q.trepte[0]?.documente ?? 0} din ${q.documente} peste 99%`,
      help: 'Ce parte din cuvintele PDF-ului a ajuns în textul extras.' },
  ]
  return (
    <Box sx={{ mt: 2.5, display: 'grid', gap: 1.5, gridTemplateColumns: 'repeat(auto-fit, minmax(170px, 1fr))' }}>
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

// ---------------------------------------------------------------- categoriile

/** Bară orizontală 0–1 cu valoarea scrisă la capăt. */
function ShareBar({ v, label }: { v: number; label: string }) {
  return (
    <Box sx={{ display: 'flex', alignItems: 'center', gap: 1, minWidth: 120 }}>
      <Box sx={{ position: 'relative', flex: 1, height: 10, borderRadius: '0 4px 4px 0', bgcolor: 'action.hover' }} role="img" aria-label={label}>
        <Box sx={{ position: 'absolute', left: 0, top: 0, bottom: 0, width: `${v * 100}%`, borderRadius: '0 4px 4px 0', bgcolor: 'primary.main' }} />
      </Box>
      <Typography variant="body2" sx={{ width: 40, textAlign: 'right' }}>{pct(v)}</Typography>
    </Box>
  )
}

function Categories({ d }: { d: DataStats }) {
  const rows = d.pe_categorie
  const big = rows.reduce((a, b) => (b.bucati > a.bucati ? b : a))
  const small = rows.reduce((a, b) => (b.bucati < a.bucati ? b : a))
  return (
    <>
      <TableContainer>
        <Table size="small" sx={TABLE_SX}>
          <TableHead>
            <TableRow>
              <TableCell>categorie</TableCell>
              <TableCell align="right">fișe</TableCell>
              <TableCell align="right">familii</TableCell>
              <TableCell align="right">chunks</TableCell>
              <TableCell align="right">chunks / fișă</TableCell>
              <TableCell sx={{ width: '28%' }}>din toate chunk-urile</TableCell>
              <TableCell align="right">cuvinte / chunk (mediana)</TableCell>
            </TableRow>
          </TableHead>
          <TableBody>
            {rows.map((r) => (
              <TableRow key={r.categorie}>
                <TableCell sx={{ fontWeight: 560 }}>{r.categorie}</TableCell>
                <TableCell align="right">{num(r.fise)}</TableCell>
                <TableCell align="right">{num(r.familii)}</TableCell>
                <TableCell align="right">{num(r.bucati)}</TableCell>
                <TableCell align="right">{dec(r.bucati_pe_fisa)}</TableCell>
                <TableCell><ShareBar v={r.procent_bucati} label={`${r.categorie}: ${pct(r.procent_bucati)} din chunks`} /></TableCell>
                <TableCell align="right">{num(r.cuvinte_mediana)}</TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
      </TableContainer>
      {rows.length > 1 && (
        <Note>
          Clasele sunt <b>dezechilibrate</b>: {big.categorie} are {pct(big.procent_bucati)} din chunks, {small.categorie} doar{' '}
          {pct(small.procent_bucati)}. Un model care răspunde mereu „{big.categorie}” are deja accuracy {pct(big.procent_bucati)},
          deci accuracy-ul singur înșală. De aceea clasificatorul e comparat după F1 macro, în care fiecare categorie cântărește la fel.
        </Note>
      )}
    </>
  )
}

// ---------------------------------------------------------------- missing values

function Missing({ d }: { d: DataStats }) {
  const total = d.lipsa.reduce((s, r) => s + r.lipsa, 0)
  const q = d.calitate
  const maxBand = Math.max(1, ...q.trepte.map((t) => t.documente))
  return (
    <>
      <Box sx={{ display: 'grid', gap: 4, gridTemplateColumns: { xs: '1fr', md: '1.3fr 1fr' }, alignItems: 'start' }}>
        <TableContainer>
          <Table size="small" sx={TABLE_SX}>
            <TableHead>
              <TableRow>
                <TableCell>câmp</TableCell>
                <TableCell align="right">lipsă</TableCell>
              </TableRow>
            </TableHead>
            <TableBody>
              {d.lipsa.map((r) => (
                <TableRow key={r.camp}>
                  <TableCell>{r.camp}</TableCell>
                  <TableCell align="right" sx={{ whiteSpace: 'nowrap', color: r.lipsa ? 'text.primary' : 'text.secondary', fontWeight: r.lipsa ? 600 : 400 }}>
                    {r.lipsa > 0 && <WarningAmberRoundedIcon sx={{ fontSize: 16, color: 'warning.main', verticalAlign: '-3px', mr: 0.5 }} />}
                    {num(r.lipsa)} din {num(r.din)}
                  </TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        </TableContainer>
        <Box>
          <Typography variant="subtitle2">Scorul de extragere al PDF-urilor ({num(q.documente)})</Typography>
          <Typography variant="caption" color="textSecondary" component="p" sx={{ mb: 1.5 }}>
            Ce parte din cuvintele PDF-ului a ajuns în textul extras. Sub 97%, documentul trebuie verificat.
          </Typography>
          <Stack spacing={1}>
            {q.trepte.map((t) => (
              <Tooltip key={t.treapta} title={`${t.treapta}: ${num(t.documente)} documente`} placement="left">
                <Box sx={{ display: 'grid', gridTemplateColumns: '64px 1fr', alignItems: 'center', gap: 1 }}>
                  <Typography variant="body2" color="textSecondary">{t.treapta}</Typography>
                  <Box sx={{ display: 'flex', alignItems: 'center', gap: 1 }}>
                    <Box sx={{ height: 14, width: `${(t.documente / maxBand) * 85}%`, minWidth: t.documente ? 4 : 0, borderRadius: '0 4px 4px 0', bgcolor: 'primary.main' }} />
                    <Typography variant="body2">{num(t.documente)}</Typography>
                  </Box>
                </Box>
              </Tooltip>
            ))}
          </Stack>
        </Box>
      </Box>
      <Note>
        {total === 0
          ? 'Nu lipsește nicio valoare: manifestul se completează la descărcare, iar ingestia refuză documentele fără text. '
          : `${total === 1 ? 'Lipsește' : 'Lipsesc'} ${plural(total, 'valoare', 'valori')}, marcate în tabel. `}
        „Missing values” care contează pentru asistent sunt altele: specificațiile pe care unele fișe nu le au (secțiunea de mai jos).
      </Note>
    </>
  )
}

// ---------------------------------------------------------------- lungimile

/** Pas „rotund” pentru axa y (1, 2, 5 × 10^k), cu ~4 diviziuni. */
function niceStep(max: number) {
  const raw = Math.max(1, max) / 4
  const p = 10 ** Math.floor(Math.log10(raw))
  return [1, 2, 5, 10].map((m) => m * p).find((s) => s >= raw) ?? raw
}

/** Bară verticală cu capătul de sus rotunjit (4px) și baza dreaptă. */
function columnPath(x: number, w: number, y: number, base: number) {
  const r = Math.min(4, w / 2, base - y)
  return `M${x},${base}V${y + r}Q${x},${y} ${x + r},${y}H${x + w - r}Q${x + w},${y} ${x + w},${y + r}V${base}Z`
}

function Lengths({ d }: { d: DataStats }) {
  const { histograma: h, pas: step, pe_categorie: boxes } = d.lungimi
  const xMax = Math.ceil(Math.max(h.length * step, d.max_cuvinte + step) / 50) * 50
  const medians = boxes.map((b) => b.mediana)
  return (
    <>
      <Box sx={{ display: 'grid', gap: 4, gridTemplateColumns: { xs: '1fr', md: '1.25fr 1fr' }, alignItems: 'start' }}>
        <Histogram d={d} xMax={xMax} />
        <BoxPlots d={d} xMax={xMax} />
      </Box>
      <Note>
        Chunk-urile au în mediană {num(d.cuvinte_mediana)} de cuvinte. Se taie după structura fișei (un tabel sau o secțiune),
        nu după un număr fix de cuvinte, de aceea lungimile sunt împrăștiate până la limita de {d.max_cuvinte}
        {Math.max(...boxes.map((b) => b.max)) > d.max_cuvinte ? ' (puțin peste ea doar cu overlap-ul dintre chunks)' : ''}.
        {boxes.length > 1 && ` Medianele pe categorie sunt între ${num(Math.min(...medians))} și ${num(Math.max(...medians))} de cuvinte: un model nu poate ghici categoria după lungime, trebuie să citească textul.`}
      </Note>
    </>
  )
}

function Histogram({ d, xMax }: { d: DataStats; xMax: number }) {
  const { histograma: h, pas: step } = d.lungimi
  const W = 520, H = 220, L = 40, R = 12, T = 18, B = 36
  const yStep = niceStep(Math.max(...h.map((b) => b.bucati)))
  const yMax = Math.ceil(Math.max(...h.map((b) => b.bucati)) / yStep) * yStep
  const X = (v: number) => L + (v / xMax) * (W - L - R)
  const Y = (v: number) => T + (1 - v / yMax) * (H - T - B)
  const base = Y(0)
  const bw = X(step) - X(0)
  const yTicks = Array.from({ length: Math.round(yMax / yStep) + 1 }, (_, i) => i * yStep)
  const xTicks = Array.from({ length: xMax / 50 + 1 }, (_, i) => i * 50)
  const refs = [
    { v: d.cuvinte_mediana, label: `mediana ${num(d.cuvinte_mediana)}`, color: INK },
    { v: d.max_cuvinte, label: `limita ${d.max_cuvinte}`, color: MUTED },
  ]
  return (
    <Box>
      <Typography variant="subtitle2" sx={{ mb: 0.5 }}>Toate chunk-urile ({num(d.bucati)})</Typography>
      <Box component="svg" viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`Histograma lungimii chunk-urilor, mediana ${d.cuvinte_mediana} de cuvinte`}
        sx={{ width: '100%', maxWidth: W, display: 'block', overflow: 'visible' }}>
        {yTicks.map((v) => (
          <g key={v}>
            <line x1={L} x2={W - R} y1={Y(v)} y2={Y(v)} stroke={GRID} />
            <text x={L - 6} y={Y(v) + 4} textAnchor="end" fontSize="10" fill={MUTED}>{num(v)}</text>
          </g>
        ))}
        {xTicks.map((v) => (
          <text key={v} x={X(v)} y={base + 14} textAnchor="middle" fontSize="10" fill={MUTED}>{v}</text>
        ))}
        <text x={(L + W - R) / 2} y={H - 4} textAnchor="middle" fontSize="10" fill={MUTED}>cuvinte în chunk</text>
        <text x={10} y={(T + base) / 2} textAnchor="middle" fontSize="10" fill={MUTED} transform={`rotate(-90 10 ${(T + base) / 2})`}>chunks</text>
        {h.map((b) => (
          <g key={b.de_la}>
            <title>{`${b.de_la}–${b.de_la + step - 1} cuvinte: ${num(b.bucati)} chunks`}</title>
            {/* zona de hover acoperă toată coloana, nu doar bara */}
            <rect x={X(b.de_la)} y={T} width={bw} height={base - T} fill="transparent" />
            {b.bucati > 0 && <path d={columnPath(X(b.de_la) + 1, bw - 2, Y(b.bucati), base)} fill={MAIN} />}
          </g>
        ))}
        {refs.map((r, i) => (
          <g key={r.label} pointerEvents="none">
            <line x1={X(r.v)} x2={X(r.v)} y1={T - 4} y2={base} stroke={r.color} strokeWidth={1} />
            <text x={X(r.v) + 4} y={T - 6 + i * 12} fontSize="10" fill={r.color}>{r.label}</text>
          </g>
        ))}
      </Box>
    </Box>
  )
}

function BoxPlots({ d, xMax }: { d: DataStats; xMax: number }) {
  const boxes = d.lungimi.pe_categorie
  const W = 400, L = labelWidth(boxes.map((b) => b.categorie), 6.4), R = 12, T = 8, ROW = 34, B = 36
  const H = T + boxes.length * ROW + B
  const X = (v: number) => L + (v / xMax) * (W - L - R)
  const xTicks = Array.from({ length: xMax / 50 + 1 }, (_, i) => i * 50)
  const bottom = T + boxes.length * ROW
  return (
    <Box>
      <Typography variant="subtitle2" sx={{ mb: 0.5 }}>Pe categorie</Typography>
      <Box component="svg" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Lungimea chunk-urilor pe categorie"
        sx={{ width: '100%', maxWidth: W, display: 'block', overflow: 'visible' }}>
        {xTicks.map((v) => (
          <g key={v}>
            <line x1={X(v)} x2={X(v)} y1={T} y2={bottom} stroke={GRID} />
            <text x={X(v)} y={bottom + 14} textAnchor="middle" fontSize="10" fill={MUTED}>{v}</text>
          </g>
        ))}
        <text x={(L + W - R) / 2} y={H - 4} textAnchor="middle" fontSize="10" fill={MUTED}>cuvinte în chunk</text>
        {boxes.map((b, i) => {
          const y = T + i * ROW + ROW / 2
          return (
            <g key={b.categorie}>
              <title>{`${b.categorie} (${num(b.n)} chunks): minim ${num(b.min)}, sfert ${num(b.q1)}, mediana ${num(b.mediana)}, trei sferturi ${num(b.q3)}, maxim ${num(b.max)}, media ${num(Math.round(b.medie))}`}</title>
              <rect x={0} y={y - ROW / 2} width={W} height={ROW} fill="transparent" />
              <text x={L - 10} y={y + 4} textAnchor="end" fontSize="11" fill={INK}>{b.categorie}</text>
              <line x1={X(b.min)} x2={X(b.max)} y1={y} y2={y} stroke={FAINT} />
              <line x1={X(b.min)} x2={X(b.min)} y1={y - 5} y2={y + 5} stroke={FAINT} />
              <line x1={X(b.max)} x2={X(b.max)} y1={y - 5} y2={y + 5} stroke={FAINT} />
              <rect x={X(b.q1)} y={y - 9} width={Math.max(1, X(b.q3) - X(b.q1))} height={18} rx={4} fill={tint(0.18)} />
              <line x1={X(b.mediana)} x2={X(b.mediana)} y1={y - 9} y2={y + 9} stroke={MAIN} strokeWidth={2.5} />
            </g>
          )
        })}
      </Box>
    </Box>
  )
}

// ---------------------------------------------------------------- compoziția

const KINDS = [
  { key: 'tabel', label: 'tabel', bg: 'primary.main', fg: 'primary.contrastText' },
  { key: 'mixt', label: 'tabel și text', bg: tint(0.4), fg: 'text.primary' },
  { key: 'text', label: 'text', bg: 'action.selected', fg: 'text.primary' },
] as const

function Composition({ d }: { d: DataStats }) {
  const rows = d.compozitie.map((r) => ({ ...r, total: r.tabel + r.mixt + r.text }))
  const all = rows.reduce((s, r) => s + r.total, 0)
  const tables = rows.reduce((s, r) => s + r.tabel, 0)
  const mostMixed = rows.reduce((a, b) => (b.mixt / b.total > a.mixt / a.total ? b : a))
  const mostText = rows.reduce((a, b) => (b.text / b.total > a.text / a.total ? b : a))
  return (
    <>
      <Stack direction="row" spacing={2.5} sx={{ mb: 1.5, flexWrap: 'wrap', rowGap: 0.5 }}>
        {KINDS.map((k) => (
          <Stack key={k.key} direction="row" spacing={0.75} sx={{ alignItems: 'center' }}>
            <Box sx={{ width: 12, height: 12, borderRadius: '3px', bgcolor: k.bg }} />
            <Typography variant="caption" color="textSecondary">{k.label}</Typography>
          </Stack>
        ))}
      </Stack>
      <Box sx={{ display: 'grid', gridTemplateColumns: `${labelWidth(rows.map((r) => r.categorie))}px 1fr`, alignItems: 'center', columnGap: 1.5, rowGap: 1 }}>
        {rows.map((r) => (
          <Box key={r.categorie} sx={{ display: 'contents' }}>
            <Typography variant="body2" noWrap title={r.categorie}>{r.categorie}</Typography>
            <Box sx={{ display: 'flex', gap: '2px', height: 26 }}>
              {KINDS.map((k, i) => {
                const n = r[k.key]
                if (!n) return null
                const share = n / r.total
                return (
                  <Tooltip key={k.key} title={`${r.categorie} · ${k.label}: ${num(n)} chunks (${pct(share)})`}>
                    <Box sx={{
                      width: `${share * 100}%`, bgcolor: k.bg, color: k.fg, display: 'flex', alignItems: 'center', justifyContent: 'center',
                      fontSize: '0.75rem', fontWeight: 560, borderRadius: i === KINDS.length - 1 || KINDS.slice(i + 1).every((x) => !r[x.key]) ? '0 4px 4px 0' : 0,
                    }}>
                      {share >= 0.1 ? pct(share) : ''}
                    </Box>
                  </Tooltip>
                )
              })}
            </Box>
          </Box>
        ))}
      </Box>
      <Note>
        {pct(tables / all)} din chunks sunt <b>tabele de specificații</b> (|Etichetă|Valoare|). Etichetele din tabele (IR Distance,
        PoE Budget, Channels) sunt indiciile principale pentru categorie, iar textul curgător (prezentări, descrieri de tehnologii)
        e partea mică: cel mai mult la {mostText.categorie} ({pct(mostText.text / mostText.total)}).
        {mostMixed.mixt / mostMixed.total >= 0.25 && ` La ${mostMixed.categorie}, ${pct(mostMixed.mixt / mostMixed.total)} din chunks amestecă tabele mici cu text.`}
      </Note>
    </>
  )
}

// ---------------------------------------------------------------- etichetele din tabele

/** Categoriile lăsate deoparte la etichete și cuvinte, pentru că au prea puține documente. */
function SmallCategories({ d }: { d: DataStats }) {
  const small = d.pe_categorie.filter((r) => !d.categorii_statistici.includes(r.categorie))
  if (small.length === 0) return null
  return (
    <Typography variant="caption" color="textSecondary" component="p" sx={{ mt: 1.5 }}>
      Nu apar aici categoriile cu mai puțin de {d.min_documente} documente ({list(small.map((r) => `${r.categorie}: ${plural(r.fise, 'document', 'documente')}`))}):
      din atât de puține documente, procentele și cuvintele ar descrie documentul, nu categoria.
    </Typography>
  )
}

function Labels({ d }: { d: DataStats }) {
  const cats = d.categorii_statistici
  const rows = d.etichete
  if (rows.length === 0) {
    return <><Typography color="textSecondary">Prea puține documente pe categorie pentru această analiză.</Typography><SmallCategories d={d} /></>
  }
  const general = rows.filter((r) => cats.every((c) => (r.parte[c] ?? 0) >= 0.8)).map((r) => r.eticheta)
  const own = rows.filter((r) => cats.filter((c) => (r.parte[c] ?? 0) > 0).length === 1 && Math.max(...Object.values(r.parte)) >= 0.8)
  // o categorie „împrumută” eticheta alteia: e în ≥ 80% din fișele unei categorii și în 30–80% din ale alteia
  const borrowed = rows.flatMap((r) => {
    const top = cats.find((c) => (r.parte[c] ?? 0) >= 0.8)
    const other = cats.find((c) => c !== top && (r.parte[c] ?? 0) >= 0.3 && (r.parte[c] ?? 0) < 0.8)
    return top && other && cats.filter((c) => (r.parte[c] ?? 0) > 0).length === 2 ? [{ label: r.eticheta, top, other, v: r.parte[other] }] : []
  })
  return (
    <>
      <TableContainer>
        <Box role="table" aria-label="Ce parte din fișe au eticheta" sx={{ display: 'grid', gridTemplateColumns: `minmax(150px, 220px) repeat(${cats.length}, minmax(64px, 1fr))`, gap: '2px', minWidth: 150 + cats.length * 66 }}>
          <Box role="row" sx={{ display: 'contents' }}>
            <Typography role="columnheader" variant="caption" color="textSecondary" sx={{ alignSelf: 'end', pb: 0.5 }}>etichetă ↓ categorie →</Typography>
            {cats.map((c) => <Typography role="columnheader" key={c} variant="caption" color="textSecondary" sx={{ textAlign: 'center', alignSelf: 'end', pb: 0.5 }}>{c}</Typography>)}
          </Box>
          {rows.map((r) => (
            <Box role="row" key={r.eticheta} sx={{ display: 'contents' }}>
              <Typography role="rowheader" variant="body2" noWrap title={r.eticheta} sx={{ alignSelf: 'center', pr: 1 }}>{r.eticheta}</Typography>
              {cats.map((c) => {
                const v = r.parte[c] ?? 0
                return (
                  <Tooltip key={c} title={`${r.eticheta}: în ${pct(v)} din fișele de ${c}`} placement="top">
                    <Box role="cell" sx={{
                      height: 28, borderRadius: '6px', display: 'flex', alignItems: 'center', justifyContent: 'center',
                      bgcolor: v === 0 ? 'action.hover' : tint(0.06 + 0.49 * v),
                      color: v === 0 ? 'text.secondary' : 'text.primary', fontSize: '0.8125rem', fontWeight: v >= 0.8 ? 600 : 400,
                    }}>{pct(v)}</Box>
                  </Tooltip>
                )
              })}
            </Box>
          ))}
        </Box>
      </TableContainer>
      <Note>
        {general.length > 0 && <>Rândurile generale ({quoted(general.slice(0, 4))}) apar în aproape toate fișele, din toate categoriile: <b>nu deosebesc categoriile</b>. </>}
        {own.length > 0 && <>Altele sunt proprii unei categorii ({quoted(own.slice(0, 4).map((r) => r.eticheta))}) și lipsesc complet în rest. </>}
        {borrowed.length > 0 && <>Categoria {borrowed[0].other} împrumută etichete de la {borrowed[0].top}: „{borrowed[0].label}” apare în {pct(borrowed[0].v)} din fișele de {borrowed[0].other}, de unde și confuziile dintre ele ale clasificatorului. </>}
        O etichetă care lipsește dintr-o fișă e o întrebare la care asistentul trebuie să spună că nu are informația.
      </Note>
      <SmallCategories d={d} />
    </>
  )
}

// ---------------------------------------------------------------- cuvintele specifice

function Words({ d }: { d: DataStats }) {
  const words = d.cuvinte_specifice.flatMap((c) => c.cuvinte.map((w) => w.cuvant))
  const artifacts = [['ft', 'ft (picioare, din conversiile de unități)'], ['dh', 'dh (prefixul codurilor DH-)']]
    .filter(([w]) => words.includes(w)).map(([, text]) => text)
  if (d.cuvinte_specifice.length === 0) {
    return <><Typography color="textSecondary">Prea puține documente pe categorie pentru această analiză.</Typography><SmallCategories d={d} /></>
  }
  return (
    <>
      <Box sx={{ display: 'grid', gap: 3, gridTemplateColumns: 'repeat(auto-fit, minmax(190px, 1fr))' }}>
        {d.cuvinte_specifice.map((c) => {
          const max = Math.max(...c.cuvinte.map((w) => w.scor))
          return (
            <Box key={c.categorie}>
              <Typography variant="subtitle2" sx={{ mb: 1 }}>{c.categorie}</Typography>
              <Stack spacing={0.5}>
                {c.cuvinte.map((w) => (
                  <Tooltip key={w.cuvant} title={`chi² ${dec(w.scor)}`} placement="right">
                    <Box sx={{ display: 'grid', gridTemplateColumns: '92px 1fr', alignItems: 'center', gap: 1 }}>
                      <Typography variant="body2" noWrap>{w.cuvant}</Typography>
                      <Box sx={{ height: 10, width: `${(w.scor / max) * 100}%`, borderRadius: '0 4px 4px 0', bgcolor: 'primary.main' }} />
                    </Box>
                  </Tooltip>
                ))}
              </Stack>
            </Box>
          )
        })}
      </Box>
      <Note>
        Lungimea barei e scorul chi², raportat la primul cuvânt al categoriei (valoarea exactă apare la trecerea mouse-ului).
        {artifacts.length > 0 && ` Apar și artefacte ale extragerii: ${list(artifacts)}.`} Toate sunt <b>în engleză</b>, iar
        întrebările vin în română: de aceea clasificatorul ales folosește embeddings multilingve bge-m3 (pagina Clasificator).
      </Note>
      <SmallCategories d={d} />
    </>
  )
}

// ---------------------------------------------------------------- harta PCA

function Pca({ d, pca }: { d: DataStats; pca: NonNullable<DataStats['pca']> }) {
  const pts = pca.puncte
  const W = 260, H = 190, P = 8
  const xs = pts.map((p) => p[0]), ys = pts.map((p) => p[1])
  const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys)
  const X = (v: number) => P + ((v - x0) / (x1 - x0 || 1)) * (W - 2 * P)
  const Y = (v: number) => H - P - ((v - y0) / (y1 - y0 || 1)) * (H - 2 * P)
  const [v1, v2] = pca.varianta
  return (
    <>
      <Box sx={{ display: 'grid', gap: 2, gridTemplateColumns: { xs: '1fr', sm: '1fr 1fr' } }}>
        {d.categorii.map((c, ci) => {
          const mine = pts.filter((p) => p[2] === ci)
          return (
            <Box key={c} sx={{ border: 1, borderColor: 'divider', borderRadius: '10px', p: 1.5 }}>
              <Typography variant="subtitle2">{c} <Typography component="span" variant="caption" color="textSecondary">· {num(mine.length)} chunks</Typography></Typography>
              <Box component="svg" viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`Chunk-urile de ${c} în planul primelor două componente principale`}
                sx={{ width: '100%', display: 'block' }}>
                <g fill={FAINT} opacity={0.35} pointerEvents="none">
                  {pts.map((p, i) => p[2] !== ci && <circle key={i} cx={X(p[0])} cy={Y(p[1])} r={1.6} />)}
                </g>
                <g fill={MAIN} opacity={0.75}>
                  {mine.map((p, i) => (
                    <circle key={i} cx={X(p[0])} cy={Y(p[1])} r={2.2}>
                      <title>{`${pca.titluri[p[3]]}${p[4] ? ` · ${p[4]}` : ''}`}</title>
                    </circle>
                  ))}
                </g>
              </Box>
            </Box>
          )
        })}
      </Box>
      <Typography variant="caption" color="textSecondary" component="p" sx={{ mt: 1 }}>
        Orizontal: prima componentă ({pct(v1)} din variație); vertical: a doua ({pct(v2)}). Aceeași scară în toate graficele.
        Treci cu mouse-ul peste un punct pentru fișa și secțiunea lui.
      </Typography>
      <Note>
        Primele două direcții explică doar {pct(v1 + v2)} din variație, iar categoriile <b>se suprapun</b> în acest plan.
        Grupurile strânse sunt fișe-surori cu chunks aproape identice, motivul pentru care cross-validation împarte datele pe familii.
        Separarea nu se vede în 2 dimensiuni, deci dacă există, e în celelalte: de aceea clasificatorul folosește toate cele
        1.024 de numere, iar pe pagina Clasificator se vede că ajung.
      </Note>
    </>
  )
}

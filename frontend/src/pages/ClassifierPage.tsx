import { useCallback, useEffect, useState, type ReactNode } from 'react'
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

import { getClassifier, type ClassifierResults } from '../api.ts'
import { ACCENT_TINT } from '../theme.ts'

/*
 * Pagina Clasificator: rezultatele calculate dinainte de scripts/clasificator.py (reports/clasificator/rezultate.json).
 * Pagina doar le afișează; metoda e explicată în notebooks/05_clasificator.ipynb.
 */

const pct = (v: number) => `${Math.round(v * 100)}%`
const dec = (v: number, d = 2) => v.toLocaleString('ro-RO', { minimumFractionDigits: d, maximumFractionDigits: d })
const signed = (v: number) => `${v >= 0 ? '+' : '−'}${dec(Math.abs(v), 3)}`
const TABLE_SX = { '& th': { color: 'text.secondary', fontWeight: 560 }, '& td, & th': { borderColor: 'divider' } } as const
const BASELINE = 'cea mai frecventă clasă'

export default function ClassifierPage() {
  const [data, setData] = useState<ClassifierResults | null>(null)
  const [error, setError] = useState<string | null>(null)

  const load = useCallback(() => {
    getClassifier()
      .then((d) => { setData(d); setError(null) })
      .catch((e) => setError(e instanceof Error ? e.message : String(e)))
  }, [])
  useEffect(() => { load() }, [load])

  return (
    <Box sx={{ px: { xs: 2, sm: 3 }, py: 3, maxWidth: 1100, mx: 'auto' }}>
      <Typography variant="h1" sx={{ fontSize: { xs: '1.5rem', sm: '1.875rem' } }}>Clasificator de categorie</Typography>
      {data && (
        <Typography color="textSecondary" sx={{ mt: 0.5 }}>
          Camere, interfoane, NVR sau switch? Antrenat pe {data.bucati.toLocaleString('ro-RO')} de chunks din {data.fise} de fișe tehnice,
          validat pe {data.familii} de familii de produse · calculat {new Date(data.generat).toLocaleString('ro-RO', { day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit' })}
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
          <Kpis data={data} />
          <Section title="Comparația modelelor" subtitle="Nested cross-validation: parametrii aleși de GridSearchCV pe datele de training ale fiecărei runde, scorul măsurat pe familii de produse nevăzute. F1 macro dă aceeași greutate fiecărei categorii.">
            <Models data={data} />
          </Section>
          <Section title="Training" subtitle="Cum învață modelul: loss-ul pe parcursul training-ului și scorul pe familii nevăzute când vede tot mai multe date.">
            <Training data={data} />
          </Section>
          <Section title="Întrebările în română" subtitle={`Modelele au învățat doar din fișe în engleză. Aici primesc întrebări de utilizator (${data.n_intrebari}, din setul de evaluare), cu și fără indiciile ușoare.`}>
            <Questions data={data} />
          </Section>
          <Section title="Unde greșește modelul ales" subtitle={`${data.ales}, pe chunks, în runda în care fiecare chunk a fost la test.`}>
            <Errors data={data} />
          </Section>
          <Section title="Categoria ca filtru în căutare?" subtitle="Căutarea hibridă din aplicație pe întrebările cu răspuns, cu și fără filtru pe categorie. „Categoria adevărată” e cel mai bun filtru posibil.">
            <SearchFilter data={data} />
          </Section>
          <Section title="Unde e folosit în aplicație" subtitle="Pe documente întregi modelul e aproape perfect, așa că îl folosim acolo.">
            <Usage data={data} />
          </Section>
          <Typography variant="caption" color="textSecondary" component="p" sx={{ mt: 3 }}>
            Metoda: notebooks/05_clasificator.ipynb. Rezultatele se recalculează cu scripts/clasificator.py, care exportă și modelul
            ales în models/clasificator_categorie.json.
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

const question = (data: ClassifierResults, model: string, variant: string) =>
  Number(data.intrebari.find((r) => r.model === model)?.[variant] ?? 0)

// ---------------------------------------------------------------- cifrele-cheie

function Kpis({ data }: { data: ClassifierResults }) {
  const chosen = data.validare.find((r) => r.model === data.ales)!
  const full = data.variante_intrebare[0]
  const bestTfidf = data.intrebari.filter((r) => r.model.startsWith('TF-IDF'))
    .reduce((a, b) => (Number(b[full]) > Number(a[full]) ? b : a))
  const docs = data.fise_corecte_vot[data.ales]
  const none = data.filtru_cautare.find((r) => r['variantă'] === 'fără filtru')
  const pred = data.filtru_cautare.find((r) => r['variantă'] === 'prezisă, mereu')
  const rule = data.regula ? ` · regula pe cod ${pct(question(data, data.regula.nume, full))}` : ''
  const tiles = [
    { label: 'F1 macro pe chunks', value: dec(chosen['F1 macro']), note: `${data.ales} · baseline ${dec(data.validare.find((r) => r.model === BASELINE)?.['F1 macro'] ?? 0)}`,
      help: 'Media F1 pe cele 4 categorii, pe familii de produse nevăzute la training.' },
    { label: 'Întrebări în română', value: pct(question(data, data.ales, full)), note: `cel mai bun TF-IDF ${pct(Number(bestTfidf[full]))}${rule}`,
      help: 'Categoria corectă pentru întrebările de utilizator, deși modelul a învățat doar din text în engleză. Regula pe cod e baza fără ML: citește prefixul codului de model.' },
    { label: 'Fișe întregi corecte', value: `${Math.round(docs * data.fise)} din ${data.fise}`, note: 'votul chunk-urilor fiecărei fișe',
      help: 'Folosit la „Adaugă document”: modelul propune categoria documentului nou.' },
    { label: 'Filtru în căutare', value: 'nefolosit', note: none && pred ? `MRR ${dec(none['MRR@10'])} fără, ${dec(pred['MRR@10'])} cu filtru` : '',
      help: 'Filtrul pe categoria prezisă nu ajută căutarea: vezi secțiunea de mai jos.' },
  ]
  return (
    <Box sx={{ mt: 2.5, display: 'grid', gap: 1.5, gridTemplateColumns: 'repeat(auto-fit, minmax(200px, 1fr))' }}>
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

// ---------------------------------------------------------------- modelele

/** O bară orizontală 0–1 cu valoarea scrisă alături; opțional, abaterea ca linie subțire. */
function Bar({ v, sd, highlight, label }: { v: number; sd?: number; highlight: boolean; label: string }) {
  const color = highlight ? 'primary.main' : 'text.disabled'
  return (
    <Box sx={{ display: 'flex', alignItems: 'center', gap: 1, minWidth: 140 }}>
      <Box sx={{ position: 'relative', flex: 1, height: 10, borderRadius: 5, bgcolor: 'action.hover' }} role="img" aria-label={label}>
        <Box sx={{ position: 'absolute', left: 0, top: 0, bottom: 0, width: `${v * 100}%`, borderRadius: 5, bgcolor: color }} />
        {sd !== undefined && sd > 0 && (
          <Box sx={{ position: 'absolute', top: 4, height: 2, bgcolor: 'text.primary', opacity: 0.5,
            left: `${Math.max(0, v - sd) * 100}%`, width: `${(Math.min(1, v + sd) - Math.max(0, v - sd)) * 100}%` }} />
        )}
      </Box>
      <Typography variant="body2" sx={{ width: 42, textAlign: 'right', fontVariantNumeric: 'tabular-nums', fontWeight: highlight ? 600 : 400 }}>
        {dec(v)}
      </Typography>
    </Box>
  )
}

function Models({ data }: { data: ClassifierResults }) {
  const [random, families] = data.impartire
  return (
    <>
      <TableContainer>
        <Table size="small" sx={TABLE_SX}>
          <TableHead>
            <TableRow>
              <TableCell>model</TableCell>
              <TableCell sx={{ width: '32%' }}>F1 macro (± abaterea între runde)</TableCell>
              <TableCell align="right">accuracy</TableCell>
              <TableCell align="right">fișe corecte</TableCell>
              <TableCell>parametri aleși de GridSearchCV</TableCell>
            </TableRow>
          </TableHead>
          <TableBody>
            {data.validare.map((r) => {
              const chosen = r.model === data.ales
              const docs = data.fise_corecte_vot[r.model]
              return (
                <TableRow key={r.model} sx={chosen ? { bgcolor: ACCENT_TINT } : undefined}>
                  <TableCell sx={{ fontWeight: chosen ? 600 : 400, whiteSpace: 'nowrap' }}>
                    {r.model}{chosen && <Chip size="small" label="ales" color="primary" sx={{ ml: 1, height: 20 }} />}
                  </TableCell>
                  <TableCell>
                    <Bar v={r['F1 macro']} sd={r['F1 macro (abatere)']} highlight={chosen} label={`F1 macro ${dec(r['F1 macro'])}`} />
                  </TableCell>
                  <TableCell align="right">{pct(r['acuratețe'])}</TableCell>
                  <TableCell align="right">{docs === undefined ? '–' : `${Math.round(docs * data.fise)}/${data.fise}`}</TableCell>
                  <TableCell sx={{ color: 'text.secondary', fontFamily: 'monospace', fontSize: '0.8rem' }}>{r['parametri aleși (cel mai des)']}</TableCell>
                </TableRow>
              )
            })}
          </TableBody>
        </Table>
      </TableContainer>
      <Typography color="textSecondary" sx={{ mt: 2, maxWidth: 820 }}>
        Pe chunks, cele patru modele sunt la egalitate: diferențele dintre ele sunt mai mici decât variația de la o rundă la alta.
        Împărțirea pe familii contează: amestecate la întâmplare, chunk-urile fișelor-surori ajung și la training, și la test, iar
        scorul crește artificial (F1 macro {dec(random['F1 macro'], 3)} la întâmplare, {dec(families['F1 macro'], 3)} pe familii).
      </Typography>
    </>
  )
}

// ---------------------------------------------------------------- training-ul

interface Series { label: string; color: string; dashed?: boolean; points: [number, number][]; band?: [number, number, number][] }

/** Grafic cu linii, în SVG (fără bibliotecă de grafice): axa x liniară sau logaritmică, axa y între yMin și yMax. */
function LineChart({ series, xLabel, yLabel, yMin, yMax, logX, xTicks, title }: {
  series: Series[]; xLabel: string; yLabel: string; yMin: number; yMax: number; logX?: boolean; xTicks: number[]; title: string
}) {
  const W = 460, H = 220, L = 46, R = 12, T = 12, B = 38
  const xs = series.flatMap((s) => s.points.map((p) => p[0]))
  const fx = (v: number) => (logX ? Math.log10(v) : v)
  const x0 = fx(Math.min(...xs)), x1 = fx(Math.max(...xs))
  const X = (v: number) => L + ((fx(v) - x0) / (x1 - x0)) * (W - L - R)
  const Y = (v: number) => T + (1 - (v - yMin) / (yMax - yMin)) * (H - T - B)
  const yTicks = Array.from({ length: 5 }, (_, i) => yMin + (i * (yMax - yMin)) / 4)
  return (
    <Box>
      <Typography variant="subtitle2" sx={{ mb: 0.5 }}>{title}</Typography>
      <Box component="svg" viewBox={`0 0 ${W} ${H}`} role="img" aria-label={title} sx={{ width: '100%', maxWidth: W, display: 'block', overflow: 'visible' }}>
        {yTicks.map((v) => (
          <g key={v}>
            <line x1={L} x2={W - R} y1={Y(v)} y2={Y(v)} stroke="var(--mui-palette-divider)" />
            <text x={L - 6} y={Y(v) + 4} textAnchor="end" fontSize="10" fill="var(--mui-palette-text-secondary)">{dec(v, 1)}</text>
          </g>
        ))}
        {xTicks.map((v) => (
          <text key={v} x={X(v)} y={H - B + 14} textAnchor="middle" fontSize="10" fill="var(--mui-palette-text-secondary)">{v.toLocaleString('ro-RO')}</text>
        ))}
        <text x={(L + W - R) / 2} y={H - 4} textAnchor="middle" fontSize="10" fill="var(--mui-palette-text-secondary)">{xLabel}</text>
        <text x={10} y={(T + H - B) / 2} textAnchor="middle" fontSize="10" fill="var(--mui-palette-text-secondary)" transform={`rotate(-90 10 ${(T + H - B) / 2})`}>{yLabel}</text>
        {series.map((s) => (
          <g key={s.label}>
            {s.band && (
              <path d={`M${s.band.map(([x, lo]) => `${X(x)},${Y(Math.max(yMin, lo))}`).join('L')}L${[...s.band].reverse().map(([x, , hi]) => `${X(x)},${Y(Math.min(yMax, hi))}`).join('L')}Z`}
                fill={s.color} opacity={0.12} />
            )}
            <polyline points={s.points.map(([x, y]) => `${X(x)},${Y(y)}`).join(' ')} fill="none" stroke={s.color}
              strokeWidth={s.dashed ? 1.25 : 2} strokeDasharray={s.dashed ? '3 3' : undefined} />
            {!s.dashed && s.points.map(([x, y]) => <circle key={x} cx={X(x)} cy={Y(y)} r={2.5} fill={s.color} />)}
          </g>
        ))}
      </Box>
      <Stack direction="row" spacing={2} sx={{ mt: 0.5, flexWrap: 'wrap', rowGap: 0.5 }}>
        {series.map((s) => (
          <Stack key={s.label} direction="row" spacing={0.75} sx={{ alignItems: 'center' }}>
            <Box sx={{ width: 16, height: 0, borderTop: `${s.dashed ? 1.5 : 2.5}px ${s.dashed ? 'dashed' : 'solid'}`, borderColor: s.color }} />
            <Typography variant="caption" color="textSecondary">{s.label}</Typography>
          </Stack>
        ))}
      </Stack>
    </Box>
  )
}

const BLUE = 'var(--mui-palette-primary-main)'
const GREY = 'var(--mui-palette-text-secondary)'

function Training({ data }: { data: ClassifierResults }) {
  const loss = data.curba_loss
  const curve = (model: string) => data.curba_invatare.filter((r) => r.model === model).sort((a, b) => a.bucati - b.bucati)
  const bge = curve('bge-m3 + LogReg'), tfidf = curve('TF-IDF + LogReg')
  const lossVal = loss[loss.length - 1]?.['loss validare'] ?? 0
  return (
    <>
      <Box sx={{ display: 'grid', gap: 4, gridTemplateColumns: { xs: '1fr', md: '1fr 1fr' } }}>
        <LineChart
          title="bge-m3 + LogReg: log loss pe parcursul training-ului"
          xLabel="iterații (scară logaritmică)" yLabel="log loss" yMin={0} yMax={1.2} logX xTicks={[1, 10, 100, 500]}
          series={[
            { label: 'training', color: GREY, points: loss.map((r) => [r['iterații'], r['loss antrenare']]) },
            { label: 'validare (familii nevăzute)', color: BLUE, points: loss.map((r) => [r['iterații'], r['loss validare']]) },
          ]}
        />
        <LineChart
          title="Learning curve: F1 macro pe validation"
          xLabel="chunks de training" yLabel="F1 macro" yMin={0.6} yMax={1} xTicks={[200, 600, 1000, 1400]}
          series={[
            { label: 'bge-m3 + LogReg', color: BLUE, points: bge.map((r) => [r.bucati, r.validare]), band: bge.map((r) => [r.bucati, r.validare - r.validare_sd, r.validare + r.validare_sd]) },
            { label: 'TF-IDF + LogReg', color: GREY, points: tfidf.map((r) => [r.bucati, r.validare]) },
            { label: 'training (ambele)', color: GREY, dashed: true, points: bge.map((r) => [r.bucati, r.antrenare]) },
          ]}
        />
      </Box>
      <Typography color="textSecondary" sx={{ mt: 2, maxWidth: 820 }}>
        Loss-ul scade repede în primele ~20 de iterații și se oprește pe la 50; pe validation nu urcă la loc (rămâne la {dec(lossVal)}),
        deci modelul nu învață pe de rost tot mai mult. Cu doar {Math.round(bge[0]?.familii ?? 0)} familii de produse F1 pe validation e
        ~{dec(bge[0]?.validare ?? 0)}; cu toate cele {Math.round(bge[bge.length - 1]?.familii ?? 0)}, ~{dec(bge[bge.length - 1]?.validare ?? 0)}.
        Curba bge-m3 e zgomotoasă (banda = abaterea între runde) din cauza clasei mici a interfoanelor. Pe training ambele modele ajung
        la F1 = 1, de aceea contează doar scorul pe familii nevăzute.
      </Typography>
    </>
  )
}

// ---------------------------------------------------------------- întrebările

function Questions({ data }: { data: ClassifierResults }) {
  const [variant, setVariant] = useState(data.variante_intrebare[0])
  const rows = data.intrebari
  return (
    <>
      <ToggleButtonGroup size="small" exclusive value={variant} onChange={(_, v) => v && setVariant(v)} aria-label="Varianta întrebării" sx={{ mb: 1.5, flexWrap: 'wrap' }}>
        {data.variante_intrebare.map((v) => <ToggleButton key={v} value={v} sx={{ px: 1.5 }}>{v}</ToggleButton>)}
      </ToggleButtonGroup>
      <Typography variant="body2" color="textSecondary" sx={{ mb: 2 }}>
        Exemplu: <Box component="span" sx={{ color: 'text.primary', fontStyle: 'italic' }}>„{data.exemple_variante[variant]}”</Box>
      </Typography>
      <Box role="table" aria-label={`Accuracy pe întrebări, ${variant}`}>
        {rows.map((r) => {
          const chosen = r.model === data.ales
          const firstRule = r.model === data.regula?.nume
          const v = Number(r[variant])
          return (
            <Box key={r.model} role="row" sx={{ display: 'grid', gridTemplateColumns: { xs: '130px 1fr', sm: '200px 1fr' }, alignItems: 'center', gap: 1.5, py: 0.75,
              ...(firstRule && { mt: 1, pt: 1.75, borderTop: 1, borderColor: 'divider' }) }}>
              <Typography role="rowheader" variant="body2" sx={{ fontWeight: chosen ? 600 : 400 }} noWrap>{r.model}</Typography>
              <Box role="cell"><Bar v={v} highlight={chosen} label={`${r.model}: ${pct(v)}`} /></Box>
            </Box>
          )
        })}
      </Box>
      <Typography color="textSecondary" sx={{ mt: 2, maxWidth: 820 }}>
        TF-IDF recunoaște doar cuvintele văzute în fișele în engleză („camera”, „NVR”, „PoE”); fără ele, ghicește. bge-m3 e multilingv:
        „Cât consumă?” ajunge aproape de „Power Consumption”. Fără cod și fără tipul produsului, întrebarea însăși devine ambiguă
        („Ce port de rețea are?”), așa că toate modelele scad.
      </Typography>
      {data.regula && (
        <Typography color="textSecondary" sx={{ mt: 1.5, maxWidth: 820 }}>
          <strong>Baza fără ML</strong> (sub linie): regula citește prefixul codului de model (IPC → camere, NVR → nvr, PFS → switch,
          VTO → interfoane), învățat din titlurile fișelor fără familia produsului întrebat; fără cod, cuvântul care spune tipul
          produsului; fără niciun indiciu, nu răspunde (numărat greșit). Pe întrebările întregi răspunde la{' '}
          {pct(data.regula.acoperire[data.variante_intrebare[0]])} și nu greșește niciodată când răspunde;
          combinată cu {data.ales}, ajunge la {pct(question(data, data.regula.combinat, data.variante_intrebare[0]))}. Când codul e
          scris în întrebare, nu are rost să-l ghicim. Modelul contează unde nu e cod: întrebările fără cod și documentele întregi.
        </Typography>
      )}
      {data.greseli_intrebari.length > 0 && (
        <>
          <Typography variant="subtitle2" sx={{ mt: 2.5, mb: 1 }}>Greșelile modelului ales pe întrebările întregi</Typography>
          <TableContainer>
            <Table size="small" sx={TABLE_SX}>
              <TableHead>
                <TableRow>
                  <TableCell>întrebare</TableCell>
                  <TableCell>corect</TableCell>
                  <TableCell>prezis</TableCell>
                  <TableCell align="right">probabilitate</TableCell>
                </TableRow>
              </TableHead>
              <TableBody>
                {data.greseli_intrebari.map((g) => (
                  <TableRow key={g.id}>
                    <TableCell>{g['întrebare']}</TableCell>
                    <TableCell>{g['adevăr']}</TableCell>
                    <TableCell sx={{ color: 'error.main' }}>{g.prezis}</TableCell>
                    <TableCell align="right">{dec(g.probabilitate)}</TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          </TableContainer>
        </>
      )}
    </>
  )
}

// ---------------------------------------------------------------- confusion matrix

function Errors({ data }: { data: ClassifierResults }) {
  const { clase, valori } = data.matrice
  const max = Math.max(...valori.flat())
  return (
    <Stack direction={{ xs: 'column', md: 'row' }} spacing={4} sx={{ alignItems: { md: 'flex-start' } }}>
      <Box>
        <Box role="table" aria-label="Confusion matrix" sx={{ display: 'grid', gridTemplateColumns: `90px repeat(${clase.length}, 72px)`, gap: 0.5 }}>
          <Box role="row" sx={{ display: 'contents' }}>
            <Typography role="columnheader" variant="caption" color="textSecondary" sx={{ alignSelf: 'end' }}>adevăr ↓ prezis →</Typography>
            {clase.map((c) => <Typography role="columnheader" key={c} variant="caption" color="textSecondary" sx={{ textAlign: 'center', alignSelf: 'end' }}>{c}</Typography>)}
          </Box>
          {valori.map((row, i) => (
            <Box role="row" key={clase[i]} sx={{ display: 'contents' }}>
              <Typography role="rowheader" variant="body2" sx={{ alignSelf: 'center' }}>{clase[i]}</Typography>
              {row.map((v, j) => {
                const diag = i === j
                const alpha = v === 0 ? 0 : 0.12 + 0.6 * Math.log(1 + v) / Math.log(1 + max)
                return (
                  <Box role="cell" key={j} sx={{
                    height: 44, borderRadius: '8px', display: 'flex', alignItems: 'center', justifyContent: 'center',
                    bgcolor: v === 0 ? 'action.hover' : diag ? `rgba(var(--mui-palette-primary-mainChannel) / ${alpha})` : `rgba(var(--mui-palette-error-mainChannel) / ${Math.min(0.35, alpha)})`,
                    fontVariantNumeric: 'tabular-nums', fontWeight: diag ? 600 : 400,
                  }}>{v}</Box>
                )
              })}
            </Box>
          ))}
        </Box>
      </Box>
      <Box sx={{ flex: 1, minWidth: 0 }}>
        <TableContainer>
          <Table size="small" sx={TABLE_SX}>
            <TableHead>
              <TableRow>
                <TableCell>categorie</TableCell>
                <TableCell align="right">precision</TableCell>
                <TableCell align="right">recall</TableCell>
                <TableCell align="right">F1</TableCell>
                <TableCell align="right">chunks</TableCell>
              </TableRow>
            </TableHead>
            <TableBody>
              {data.per_categorie.map((r) => (
                <TableRow key={r.categorie}>
                  <TableCell>{r.categorie}</TableCell>
                  <TableCell align="right">{dec(r.precizie)}</TableCell>
                  <TableCell align="right">{dec(r.recall)}</TableCell>
                  <TableCell align="right" sx={{ fontWeight: 600 }}>{dec(r.F1)}</TableCell>
                  <TableCell align="right">{r['bucăți'].toLocaleString('ro-RO')}</TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        </TableContainer>
        <Typography color="textSecondary" sx={{ mt: 2 }}>
          Interfoanele sunt cea mai mică clasă și au scorul cel mai mic. Chunk-urile greșite sunt mai ales cele fără o categorie clară:
          descrieri de tehnologii Dahua comune camerelor și NVR-urilor (SMD Plus, Smart Codec) sau rânduri generice „General”
          (temperatură, greutate, certificări).
        </Typography>
      </Box>
    </Stack>
  )
}

// ---------------------------------------------------------------- filtrul în căutare

function SearchFilter({ data }: { data: ClassifierResults }) {
  const diff = (v: string) => data.filtru_diferente.find((d) => d['variantă'] === v)
  const combined = data.regula && data.filtru_cautare.some((r) => r['variantă'] === data.regula!.combinat)
  return (
    <>
      <TableContainer>
        <Table size="small" sx={TABLE_SX}>
          <TableHead>
            <TableRow>
              <TableCell>filtru</TableCell>
              <TableCell align="right">Hit@1</TableCell>
              <TableCell align="right">Hit@5</TableCell>
              <TableCell align="right">MRR@10</TableCell>
              <TableCell align="right">față de „fără filtru” (interval 95%)</TableCell>
            </TableRow>
          </TableHead>
          <TableBody>
            {data.filtru_cautare.map((r) => {
              const d = diff(r['variantă'])
              return (
                <TableRow key={r['variantă']}>
                  <TableCell>{r['variantă']}</TableCell>
                  <TableCell align="right">{pct(r['Hit@1'])}</TableCell>
                  <TableCell align="right">{pct(r['Hit@5'])}</TableCell>
                  <TableCell align="right" sx={{ fontWeight: 600 }}>{dec(r['MRR@10'], 3)}</TableCell>
                  <TableCell align="right" sx={{ color: 'text.secondary', fontVariantNumeric: 'tabular-nums' }}>
                    {d ? `${signed(d.dif)} [${signed(d.lo)}; ${signed(d.hi)}]` : '–'}
                  </TableCell>
                </TableRow>
              )
            })}
          </TableBody>
        </Table>
      </TableContainer>
      <Alert severity="info" sx={{ mt: 2.5, borderRadius: '12px' }}>
        <strong>Decizia: în chat nu filtrăm după categorie.</strong> Nici filtrul perfect nu crește MRR
        {combined && <>, nici „{data.regula!.combinat}” ({pct(question(data, data.regula!.combinat, data.variante_intrebare[0]))} corect pe întrebări)</>}:
        întrebările conțin codul de model, iar fără filtru primul chunk e deja din fișa cerută în {pct(data.fisa_corecta_fara_filtru)} din cazuri. Cu categoria
        prezisă, media scade (intervalul include zero, deci scăderea nu e sigură), dar la întrebările clasificate greșit fișa bună
        dispare complet din căutare. Câștigul posibil e doar la întrebările despre tehnologii, fără cod de model, prea puține
        (8) ca să tragem o concluzie.
      </Alert>
    </>
  )
}

// ---------------------------------------------------------------- folosirea

function Usage({ data }: { data: ClassifierResults }) {
  const docs = data.fise_corecte_vot[data.ales]
  const nc = data.necunoscute
  return (
    <>
      <Box component="ol" sx={{ m: 0, pl: 2.5, '& li': { mb: 1 }, maxWidth: 820 }}>
        <li><Typography>În pagina <strong>Date → Adaugă document</strong>, după ce alegi un PDF sau un link, aplicația îl citește și îl împarte
          în chunks, la fel ca la încărcare.</Typography></li>
        <li><Typography>Fiecare chunk primește o categorie: embedding-ul lui bge-m3 trece prin Logistic Regression (o matrice de 4 × 1.024 și un vector,
          exportate din notebook; backend-ul le aplică cu numpy, fără scikit-learn).</Typography></li>
        {nc && (
          <li><Typography>Aplicația verifică și dacă documentul <strong>seamănă cu fișele de training</strong>: pentru fiecare chunk, cosinusul cu
            cel mai apropiat dintre cele {data.bucati.toLocaleString('ro-RO')} de chunks de training; scorul documentului e mediana. Sub pragul
            de {dec(nc.praguri[nc.semnal_ales])}, nu propune nicio categorie.</Typography></li>
        )}
        <li><Typography>Altfel, categoria propusă e votul majoritar al chunk-urilor și completează câmpul „Categorie”; omul o confirmă sau o schimbă.
          În validare, votul a nimerit {Math.round(docs * data.fise)} din {data.fise} de fișe.</Typography></li>
      </Box>
      {nc ? <Unknown nc={nc} /> : (
        <Typography color="textSecondary" sx={{ maxWidth: 820 }}>Limită: modelul știe doar categoriile pe care a fost antrenat
          ({data.matrice.clase.join(', ')}). Pentru un document de alt fel propune tot una dintre ele, așa că propunerea trebuie verificată.</Typography>
      )}
    </>
  )
}

const SIGNALS: [string, string][] = [['probabilitate', 'probabilitatea (fără verificare)'], ['centru', 'centrul categoriei'], ['vecin', 'cel mai apropiat chunk']]

function Unknown({ nc }: { nc: NonNullable<ClassifierResults['necunoscute']> }) {
  return (
    <Box sx={{ mt: 2.5 }}>
      <Typography variant="subtitle2" sx={{ mb: 0.5 }}>Documente pe care modelul nu le cunoaște</Typography>
      <Typography color="textSecondary" sx={{ mb: 1.5, maxWidth: 820 }}>
        Ce parte din fiecare grup e <strong>recunoscută</strong>. Pragul fiecărui semnal lasă să treacă {pct(1 - nc.cuantila)} din
        fișele cunoscute, fiecare comparată doar cu familiile de produse din training-ul rundei ei.
      </Typography>
      <TableContainer>
        <Table size="small" sx={TABLE_SX}>
          <TableHead>
            <TableRow>
              <TableCell>documente</TableCell>
              <TableCell align="right">nr.</TableCell>
              {SIGNALS.map(([k, label]) => (
                <TableCell key={k} align="right" sx={k === nc.semnal_ales ? { color: 'text.primary !important' } : undefined}>
                  {label}{k === nc.semnal_ales ? ' · folosit' : ''}
                </TableCell>
              ))}
            </TableRow>
          </TableHead>
          <TableBody>
            {nc.rezumat.map((r) => (
              <TableRow key={r.grup}>
                <TableCell>{r.grup}</TableCell>
                <TableCell align="right">{r.documente}</TableCell>
                {SIGNALS.map(([k]) => (
                  <TableCell key={k} align="right" sx={{ fontWeight: k === nc.semnal_ales ? 600 : 400, fontVariantNumeric: 'tabular-nums' }}>
                    {pct(Number(r[k]))}
                  </TableCell>
                ))}
              </TableRow>
            ))}
            <TableRow>
              <TableCell sx={{ color: 'text.secondary' }}>AUC (fișe cunoscute față de documentele de respins)</TableCell>
              <TableCell />
              {SIGNALS.map(([k]) => <TableCell key={k} align="right" sx={{ color: 'text.secondary' }}>{dec(nc.auc[k])}</TableCell>)}
            </TableRow>
          </TableBody>
        </Table>
      </TableContainer>
      <Typography color="textSecondary" sx={{ mt: 2, maxWidth: 820 }}>
        Probabilitatea nu ajută: pagini fără nicio legătură (example.com, o definiție din dexonline) primesc „camere” cu
        probabilitate peste 0,95. Similaritatea cu cel mai apropiat chunk le respinge pe toate, cu marjă mare, și recunoaște
        camerele din familii pe care corpusul nu le are (HDCVI, PTZ). <strong>Limita:</strong> fișele Dahua din alte categorii
        (alarme, control acces, monitoare, accesorii) trec de obicei, pentru că au același format și secțiuni comune
        (alimentare, temperatură, dimensiuni). Pentru ele propunerea rămâne de verificat.
      </Typography>
    </Box>
  )
}

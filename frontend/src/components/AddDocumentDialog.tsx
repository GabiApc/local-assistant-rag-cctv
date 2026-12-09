import { useRef, useState } from 'react'
import Alert from '@mui/material/Alert'
import Autocomplete from '@mui/material/Autocomplete'
import Box from '@mui/material/Box'
import Button from '@mui/material/Button'
import Dialog from '@mui/material/Dialog'
import DialogActions from '@mui/material/DialogActions'
import DialogContent from '@mui/material/DialogContent'
import DialogTitle from '@mui/material/DialogTitle'
import LinearProgress from '@mui/material/LinearProgress'
import Collapse from '@mui/material/Collapse'
import Stack from '@mui/material/Stack'
import Tab from '@mui/material/Tab'
import Tabs from '@mui/material/Tabs'
import TextField from '@mui/material/TextField'
import Typography from '@mui/material/Typography'
import UploadFileOutlinedIcon from '@mui/icons-material/UploadFileOutlined'
import PictureAsPdfOutlinedIcon from '@mui/icons-material/PictureAsPdfOutlined'
import ExpandMoreRoundedIcon from '@mui/icons-material/ExpandMoreRounded'

import { addDocumentUrl, suggestCategory, uploadDocument, type CategorySuggestion, type DocumentMeta, type IngestResult } from '../api.ts'

const DOC_TYPES = ['fisa_tehnica', 'manual_utilizare', 'manual_instalare', 'articol', 'release_notes', 'glosar']
const MAX_MB = 100

interface Props {
  open: boolean
  categories: string[]
  docTypes: string[]
  onClose: () => void
  onAdded: (result: IngestResult) => void
}

/** Adaugă un document în baza de cunoștințe: PDF de pe calculator sau link (PDF / pagină web). */
export default function AddDocumentDialog({ open, categories, docTypes, onClose, onAdded }: Props) {
  const [mode, setMode] = useState<'file' | 'url'>('file')
  const [file, setFile] = useState<File | null>(null)
  const [url, setUrl] = useState('')
  const [category, setCategory] = useState('')
  const [docType, setDocType] = useState('')
  const [details, setDetails] = useState(false)      // „Detalii opționale”, închise implicit
  const [vendor, setVendor] = useState('')
  const [title, setTitle] = useState('')
  const [sourceUrl, setSourceUrl] = useState('')
  const [dragOver, setDragOver] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const inputRef = useRef<HTMLInputElement>(null)

  // Categoria propusă de clasificator (notebook-ul 05): documentul e citit și împărțit în chunks, iar
  // chunk-urile votează. Completează câmpul doar dacă e gol sau dacă tot clasificatorul l-a completat înainte.
  const [suggestion, setSuggestion] = useState<CategorySuggestion | null>(null)
  const [suggesting, setSuggesting] = useState(false)
  const [suggestError, setSuggestError] = useState<string | null>(null)
  const autoCategory = useRef<string | null>(null)
  const suggestAbort = useRef<AbortController | null>(null)
  const suggestedUrl = useRef('')

  function cancelSuggestion() {
    suggestAbort.current?.abort()
    suggestAbort.current = null
    setSuggesting(false); setSuggestion(null); setSuggestError(null)
  }

  async function requestSuggestion(src: { file: File } | { url: string }) {
    cancelSuggestion()
    const ctrl = new AbortController()
    suggestAbort.current = ctrl
    setSuggesting(true)
    try {
      const s = await suggestCategory(src, ctrl.signal)
      if (ctrl.signal.aborted) return
      setSuggestion(s)
      setCategory((cur) => {
        if (cur.trim() !== '' && cur !== autoCategory.current) return cur      // scrisă de om: nu o schimbăm
        // document necunoscut: nu propunem nimic, iar categoria pusă automat pentru documentul de dinainte se golește
        autoCategory.current = s.known === false ? '' : s.category
        return autoCategory.current
      })
    } catch (e) {
      if (!ctrl.signal.aborted) setSuggestError(e instanceof Error ? e.message : String(e))
    } finally {
      if (suggestAbort.current === ctrl) { suggestAbort.current = null; setSuggesting(false) }
    }
  }

  function reset() {
    setFile(null); setUrl(''); setTitle(''); setSourceUrl(''); setVendor(''); setDocType('')
    setError(null); cancelSuggestion(); suggestedUrl.current = ''
    // categoria rămâne: de obicei adaugi mai multe documente din aceeași categorie
  }

  function suggestFromUrl() {
    const u = url.trim()
    if (/^https?:\/\/\S+$/.test(u) && u !== suggestedUrl.current) {
      suggestedUrl.current = u
      requestSuggestion({ url: u })
    }
  }

  function pickFile(f: File | undefined | null) {
    setError(null)
    if (!f) return
    if (!f.name.toLowerCase().endsWith('.pdf') && f.type !== 'application/pdf') {
      setError('Alege un fișier PDF.')
      return
    }
    if (f.size > MAX_MB * 1024 * 1024) {
      setError(`Fișierul depășește ${MAX_MB} MB.`)
      return
    }
    setFile(f)
    requestSuggestion({ file: f })
  }

  const ready = category.trim() !== '' && (mode === 'file' ? file !== null : /^https?:\/\/\S+$/.test(url.trim()))

  async function submit() {
    if (!ready || busy) return
    setBusy(true)
    setError(null)
    const meta: DocumentMeta = {
      category: category.trim(), vendor: vendor.trim(), doc_type: docType.trim(),
      title: title.trim(), source_url: sourceUrl.trim(),
    }
    try {
      const result = mode === 'file' ? await uploadDocument(file!, meta) : await addDocumentUrl(url.trim(), meta)
      reset()
      onAdded(result)
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
    } finally {
      setBusy(false)
    }
  }

  const typeOptions = [...new Set([...DOC_TYPES, ...docTypes])]

  return (
    <Dialog
      open={open}
      onClose={busy ? undefined : onClose}          // în timpul procesării dialogul nu se închide
      fullWidth
      maxWidth="sm"
      slotProps={{ paper: { sx: { borderRadius: '16px', backgroundImage: 'none' } } }}
    >
      <DialogTitle sx={{ pb: 0.5 }}>Adaugă document</DialogTitle>
      <DialogContent>
        <Tabs value={mode} onChange={(_, v) => { setMode(v); setError(null); cancelSuggestion(); suggestedUrl.current = '' }} sx={{ mb: 2.5, borderBottom: 1, borderColor: 'divider' }}>
          <Tab value="file" label="Fișier PDF" disabled={busy} />
          <Tab value="url" label="Link" disabled={busy} />
        </Tabs>

        <Stack spacing={2}>
          {mode === 'file' ? (
            <Box
              role="button"
              tabIndex={0}
              aria-label="Alege un fișier PDF"
              onClick={() => !busy && inputRef.current?.click()}
              onKeyDown={(e) => { if ((e.key === 'Enter' || e.key === ' ') && !busy) { e.preventDefault(); inputRef.current?.click() } }}
              onDragOver={(e) => { e.preventDefault(); setDragOver(true) }}
              onDragLeave={() => setDragOver(false)}
              onDrop={(e) => { e.preventDefault(); setDragOver(false); if (!busy) pickFile(e.dataTransfer.files[0]) }}
              sx={{
                p: 3, textAlign: 'center', cursor: busy ? 'default' : 'pointer', borderRadius: '12px',
                border: '1.5px dashed', borderColor: dragOver ? 'primary.main' : 'divider',
                bgcolor: dragOver ? 'action.hover' : 'transparent', transition: 'border-color .15s, background-color .15s',
                '&:hover': { borderColor: busy ? 'divider' : 'text.disabled' },
                '&:focus-visible': { outline: '2px solid var(--mui-palette-primary-main)', outlineOffset: 2 },
              }}
            >
              <input
                ref={inputRef}
                type="file"
                accept="application/pdf,.pdf"
                hidden
                onChange={(e) => { pickFile(e.target.files?.[0]); e.target.value = '' }}
              />
              {file ? (
                <Stack direction="row" spacing={1.5} sx={{ alignItems: 'center', justifyContent: 'center' }}>
                  <PictureAsPdfOutlinedIcon color="primary" />
                  <Box sx={{ textAlign: 'left', minWidth: 0 }}>
                    <Typography noWrap sx={{ fontWeight: 560 }}>{file.name}</Typography>
                    <Typography variant="caption" color="textSecondary">
                      {(file.size / 1024 / 1024).toLocaleString('ro-RO', { maximumFractionDigits: 1 })} MB · click pentru alt fișier
                    </Typography>
                  </Box>
                </Stack>
              ) : (
                <>
                  <UploadFileOutlinedIcon sx={{ color: 'text.secondary', mb: 0.5 }} />
                  <Typography>Trage un PDF aici sau <Box component="span" sx={{ color: 'primary.main', fontWeight: 560 }}>alege un fișier</Box></Typography>
                  <Typography variant="caption" color="textSecondary">Fișe tehnice, manuale, articole · maxim {MAX_MB} MB</Typography>
                </>
              )}
            </Box>
          ) : (
            <TextField
              label="Link"
              placeholder="https://..."
              value={url}
              onChange={(e) => setUrl(e.target.value)}
              onBlur={suggestFromUrl}
              onKeyDown={(e) => { if (e.key === 'Enter') suggestFromUrl() }}
              disabled={busy}
              autoFocus
              helperText="Link direct spre un PDF (butonul „Download”) sau o pagină web cu text"
            />
          )}

          <Autocomplete
            freeSolo
            options={categories}
            inputValue={category}
            onInputChange={(_, v) => setCategory(v)}
            disabled={busy}
            renderInput={(params) => (
              <TextField {...params} label="Categorie" required helperText={
                <CategoryHelp suggesting={suggesting} suggestion={suggestion} error={suggestError} category={category}
                  onUse={(c) => { autoCategory.current = c; setCategory(c) }} />
              } />
            )}
          />

          {/* Producătorul intră în contextul fiecărui chunk (deci în embeddings) și în regula „am doar fișe <producător>” */}
          <TextField label="Producător" placeholder="ex: Dahua, Hikvision" value={vendor} onChange={(e) => setVendor(e.target.value)} disabled={busy}
            helperText="Intră în contextul fiecărui chunk: ajută căutarea să deosebească producătorii" />

          {/* Limba nu se mai cere: se detectează din text la încărcare (ingestion/quality.py) */}
          <Box>
            <Button
              size="small"
              color="inherit"
              onClick={() => setDetails((d) => !d)}
              aria-expanded={details}
              aria-controls="detalii-optionale"
              endIcon={<ExpandMoreRoundedIcon sx={{ transition: 'transform .2s', transform: details ? 'rotate(180deg)' : 'none' }} />}
              sx={{ color: 'text.secondary', px: 1, ml: -1 }}
            >
              Detalii opționale{(docType || title || sourceUrl) && !details ? ' · completate' : ''}
            </Button>
            <Collapse in={details} id="detalii-optionale">
              <Stack spacing={2} sx={{ pt: 1.5 }}>
                <Autocomplete
                  freeSolo
                  options={typeOptions}
                  inputValue={docType}
                  onInputChange={(_, v) => setDocType(v)}
                  disabled={busy}
                  renderInput={(params) => (
                    <TextField {...params} label="Tip document" helperText={mode === 'url' ? 'Implicit: articol pentru pagini web' : 'Doar pentru organizare în pagina Date'} />
                  )}
                />
                {mode === 'file' && (
                  <>
                    <TextField label="Titlu" placeholder="Implicit: titlul din proprietățile PDF-ului sau numele fișierului" value={title} onChange={(e) => setTitle(e.target.value)} disabled={busy} />
                    <TextField label="Link sursă" placeholder="De unde e luat documentul (pentru README)" value={sourceUrl} onChange={(e) => setSourceUrl(e.target.value)} disabled={busy} />
                  </>
                )}
              </Stack>
            </Collapse>
          </Box>

          {busy && (
            <Box>
              <LinearProgress sx={{ borderRadius: 1 }} />
              <Typography variant="caption" color="textSecondary" sx={{ display: 'block', mt: 1 }}>
                Extrag textul, îl împart în chunks și calculez embeddings. La manualele mari poate dura un minut.
              </Typography>
            </Box>
          )}
          {error && <Alert severity="error">{error}</Alert>}
        </Stack>
      </DialogContent>
      <DialogActions sx={{ px: 3, pb: 2.5 }}>
        <Button color="inherit" onClick={onClose} disabled={busy}>Anulează</Button>
        <Button variant="contained" disableElevation onClick={submit} disabled={!ready || busy}>
          {busy ? 'Se încarcă…' : 'Adaugă'}
        </Button>
      </DialogActions>
    </Dialog>
  )
}

/** Textul de sub câmpul Categorie: ce propune clasificatorul și cât de sigur e. */
function CategoryHelp({ suggesting, suggestion, error, category, onUse }: {
  suggesting: boolean
  suggestion: CategorySuggestion | null
  error: string | null
  category: string
  onUse: (c: string) => void
}) {
  if (suggesting) return <>Clasificatorul citește documentul și propune categoria…</>
  if (error) return <>Nu am putut propune o categorie ({error}). Scrie-o tu.</>
  if (!suggestion) return <>Se propune automat după ce alegi documentul; o categorie nouă se creează automat</>
  if (suggestion.known === false) {
    const sim = (v: number | null) => (v ?? 0).toLocaleString('ro-RO', { minimumFractionDigits: 2, maximumFractionDigits: 2 })
    return (
      <Box component="span" sx={{ color: 'warning.main' }}>
        Documentul nu seamănă cu fișele tehnice pe care a învățat clasificatorul (asemănare {sim(suggestion.similarity)},
        prag {sim(suggestion.threshold)}), așa că nu propun o categorie. Scrie-o tu.
      </Box>
    )
  }
  const n = suggestion.votes[suggestion.category] ?? 0
  const votes = `${n} din ${suggestion.chunks} ${suggestion.chunks === 1 ? 'chunk' : 'chunks'}`
  const unsure = suggestion.share < 0.6 ? ' · nesigur, verifică' : ''
  const known = `știe doar: ${suggestion.classes.join(', ')}`
  if (category.trim() === suggestion.category) {
    return <>Propusă de clasificator ({votes}{unsure}) · {known}</>
  }
  return (
    <>
      Clasificatorul ar alege „{suggestion.category}” ({votes}{unsure}).{' '}
      <Box component="button" type="button" onClick={() => onUse(suggestion.category)}
        sx={{ p: 0, border: 0, background: 'none', color: 'primary.main', font: 'inherit', fontWeight: 560, cursor: 'pointer', '&:hover': { textDecoration: 'underline' } }}>
        Folosește
      </Box>
    </>
  )
}

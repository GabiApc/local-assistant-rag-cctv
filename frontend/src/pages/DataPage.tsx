import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import Alert from '@mui/material/Alert'
import Box from '@mui/material/Box'
import Button from '@mui/material/Button'
import Chip from '@mui/material/Chip'
import CircularProgress from '@mui/material/CircularProgress'
import Dialog from '@mui/material/Dialog'
import DialogActions from '@mui/material/DialogActions'
import DialogContent from '@mui/material/DialogContent'
import DialogContentText from '@mui/material/DialogContentText'
import DialogTitle from '@mui/material/DialogTitle'
import IconButton from '@mui/material/IconButton'
import InputAdornment from '@mui/material/InputAdornment'
import Link from '@mui/material/Link'
import MenuItem from '@mui/material/MenuItem'
import Paper from '@mui/material/Paper'
import Snackbar from '@mui/material/Snackbar'
import Stack from '@mui/material/Stack'
import Table from '@mui/material/Table'
import TableBody from '@mui/material/TableBody'
import TableCell from '@mui/material/TableCell'
import TableContainer from '@mui/material/TableContainer'
import TableHead from '@mui/material/TableHead'
import TablePagination from '@mui/material/TablePagination'
import TableRow from '@mui/material/TableRow'
import TextField from '@mui/material/TextField'
import Tooltip from '@mui/material/Tooltip'
import Typography from '@mui/material/Typography'
import AddRoundedIcon from '@mui/icons-material/AddRounded'
import ClearRoundedIcon from '@mui/icons-material/ClearRounded'
import SearchRoundedIcon from '@mui/icons-material/SearchRounded'
import DeleteOutlineRoundedIcon from '@mui/icons-material/DeleteOutlineRounded'
import LanguageRoundedIcon from '@mui/icons-material/LanguageRounded'
import PictureAsPdfOutlinedIcon from '@mui/icons-material/PictureAsPdfOutlined'

import { deleteDocument, listDocuments, type DocumentInfo, type DocumentList, type ExtractionQuality, type IngestResult } from '../api.ts'
import AddDocumentDialog from '../components/AddDocumentDialog.tsx'
import { plural } from '../format.ts'
import { ACCENT_TINT } from '../theme.ts'
import DataAnalysis from './DataAnalysis.tsx'

const HIDE_XS = { display: { xs: 'none', md: 'table-cell' } } as const

const PAGE_SIZES = [10, 25, 50, 100]
const PAGER_ARIA = { first: 'Prima pagină', last: 'Ultima pagină', next: 'Pagina următoare', previous: 'Pagina anterioară' } as const
const ALL = ''

/** Text pentru căutare: litere mici, fără diacritice („fișă” găsește și „fisa”). */
function norm(s: string) {
  return s.normalize('NFD').replace(/\p{M}/gu, '').toLowerCase()
}

export default function DataPage() {
  const [data, setData] = useState<DocumentList | null>(null)
  const [loadError, setLoadError] = useState<string | null>(null)
  const [adding, setAdding] = useState(false)
  const [toDelete, setToDelete] = useState<DocumentInfo | null>(null)
  const [deleting, setDeleting] = useState(false)
  const [notice, setNotice] = useState<{ text: string; severity: 'success' | 'warning' | 'error' } | null>(null)
  const [page, setPage] = useState(0)
  const [rowsPerPage, setRowsPerPage] = useState(25)
  const tableRef = useRef<HTMLDivElement>(null)
  const [query, setQuery] = useState('')
  const [category, setCategory] = useState(ALL)
  const [docType, setDocType] = useState(ALL)

  const load = useCallback(() => {
    listDocuments()
      .then((d) => { setData(d); setLoadError(null) })
      .catch((e) => setLoadError(e instanceof Error ? e.message : String(e)))
  }, [])

  useEffect(() => { load() }, [load])

  function onAdded(r: IngestResult) {
    setAdding(false)
    setNotice({
      text: `Adăugat: ${r.title} · ${plural(r.chunks, 'chunk', 'chunks')}${r.warning ? `. Atenție: ${r.warning}` : ''}`,
      severity: r.warning ? 'warning' : 'success',
    })
    load()
  }

  async function confirmDelete() {
    if (!toDelete) return
    setDeleting(true)
    try {
      await deleteDocument(toDelete.id)
      setNotice({ text: `Șters: ${toDelete.title ?? toDelete.uri}`, severity: 'success' })
      load()
    } catch (e) {
      setNotice({ text: e instanceof Error ? e.message : String(e), severity: 'error' })
    } finally {
      setDeleting(false)
      setToDelete(null)
    }
  }

  const docs = useMemo(() => data?.documents ?? [], [data])
  const totalChunks = docs.reduce((s, d) => s + d.n_chunks, 0)

  // opțiunile filtrelor: ce apare efectiv în documente, plus ce declară backend-ul
  const categoryOptions = useMemo(
    () => [...new Set([...(data?.categories ?? []), ...docs.map((d) => d.category).filter((c): c is string => !!c)])].sort(),
    [data, docs],
  )
  const docTypeOptions = useMemo(
    () => [...new Set([...(data?.doc_types ?? []), ...docs.map((d) => d.doc_type).filter((t): t is string => !!t)])].sort(),
    [data, docs],
  )

  const filtered = useMemo(() => {
    const words = norm(query).split(/\s+/).filter(Boolean)
    return docs.filter((d) => {
      if (category !== ALL && d.category !== category) return false
      if (docType !== ALL && d.doc_type !== docType) return false
      if (words.length === 0) return true
      const hay = norm([d.title, d.vendor, d.uri, d.category, d.doc_type].filter(Boolean).join(' '))
      return words.every((w) => hay.includes(w))
    })
  }, [docs, query, category, docType])
  const filtering = query.trim() !== '' || category !== ALL || docType !== ALL

  // după o ștergere pagina curentă poate rămâne goală: o aducem la ultima pagină existentă
  const currentPage = Math.min(page, Math.max(0, Math.ceil(filtered.length / rowsPerPage) - 1))
  const pageDocs = filtered.slice(currentPage * rowsPerPage, (currentPage + 1) * rowsPerPage)

  function goToPage(p: number) {
    setPage(p)
    tableRef.current?.scrollTo({ top: 0 })
  }

  function clearFilters() {
    setQuery('')
    setCategory(ALL)
    setDocType(ALL)
    goToPage(0)
  }

  return (
    <Box sx={{ px: { xs: 2, sm: 3 }, py: 3, maxWidth: 1100, mx: 'auto' }}>
      <Stack direction="row" spacing={2} sx={{ alignItems: 'flex-end', mb: 2.5 }}>
        <Box sx={{ flexGrow: 1, minWidth: 0 }}>
          <Typography variant="h1" sx={{ fontSize: { xs: '1.5rem', sm: '1.875rem' } }}>Documente</Typography>
          {data && (
            <Typography color="textSecondary" sx={{ mt: 0.5 }}>
              {plural(docs.length, 'document', 'documente')} · {plural(totalChunks, 'chunk', 'chunks')} · {plural(data.categories.length, 'categorie', 'categorii')}
              {filtering && ` · ${filtered.length} afișate`}
            </Typography>
          )}
        </Box>
        <Button variant="contained" disableElevation startIcon={<AddRoundedIcon />} onClick={() => setAdding(true)} sx={{ flexShrink: 0, borderRadius: '10px' }}>
          Adaugă document
        </Button>
      </Stack>

      <Paper variant="outlined" sx={{ backgroundImage: 'none', overflow: 'hidden', borderRadius: '14px' }}>
        {loadError ? (
          <Alert severity="error" sx={{ m: 2 }} action={<Button color="inherit" size="small" onClick={load}>Reîncearcă</Button>}>
            Nu am putut încărca lista: {loadError}
          </Alert>
        ) : !data ? (
          <Box sx={{ p: 5, display: 'flex', justifyContent: 'center' }}><CircularProgress size={28} /></Box>
        ) : docs.length === 0 ? (
          <Box sx={{ p: 5, textAlign: 'center' }}>
            <Typography sx={{ fontWeight: 560 }}>Niciun document încărcat</Typography>
            <Typography color="textSecondary" sx={{ mt: 0.5 }}>Adaugă o fișă tehnică, un manual sau un link ca să poți pune întrebări despre el.</Typography>
          </Box>
        ) : (
          <>
          <Stack direction={{ xs: 'column', sm: 'row' }} spacing={1.5} sx={{ p: 1.5, borderBottom: 1, borderColor: 'divider', alignItems: { sm: 'center' } }}>
            <TextField
              size="small"
              placeholder="Caută după model, vendor sau fișier…"
              value={query}
              onChange={(e) => { setQuery(e.target.value); goToPage(0) }}
              sx={{ flexGrow: 1, minWidth: 0 }}
              slotProps={{
                htmlInput: { 'aria-label': 'Caută documente' },
                input: {
                  startAdornment: <InputAdornment position="start"><SearchRoundedIcon fontSize="small" /></InputAdornment>,
                  endAdornment: query ? (
                    <InputAdornment position="end">
                      <IconButton size="small" edge="end" onClick={() => { setQuery(''); goToPage(0) }} aria-label="Șterge căutarea">
                        <ClearRoundedIcon fontSize="small" />
                      </IconButton>
                    </InputAdornment>
                  ) : undefined,
                },
              }}
            />
            <Stack direction="row" spacing={1.5}>
              <TextField
                select size="small" label="Categorie" value={category}
                onChange={(e) => { setCategory(e.target.value); goToPage(0) }}
                sx={{ minWidth: 150, flex: { xs: 1, sm: 'none' } }}
              >
                <MenuItem value={ALL}>Toate</MenuItem>
                {categoryOptions.map((c) => <MenuItem key={c} value={c}>{c}</MenuItem>)}
              </TextField>
              <TextField
                select size="small" label="Tip" value={docType}
                onChange={(e) => { setDocType(e.target.value); goToPage(0) }}
                sx={{ minWidth: 150, flex: { xs: 1, sm: 'none' } }}
              >
                <MenuItem value={ALL}>Toate</MenuItem>
                {docTypeOptions.map((t) => <MenuItem key={t} value={t}>{t.replaceAll('_', ' ')}</MenuItem>)}
              </TextField>
            </Stack>
          </Stack>
          {/* tabelul se derulează în interior (antet fix), nu toată pagina */}
          <TableContainer ref={tableRef} sx={{ maxHeight: 'max(320px, calc(100dvh - 360px))' }}>
            <Table stickyHeader size="small" sx={{ '& th': { color: 'text.secondary', fontWeight: 560, whiteSpace: 'nowrap' }, '& td, & th': { borderColor: 'divider' } }}>
              <TableHead>
                <TableRow>
                  <TableCell>Document</TableCell>
                  <TableCell>Categorie</TableCell>
                  <TableCell sx={HIDE_XS}>Tip</TableCell>
                  <TableCell sx={HIDE_XS}>Limbă</TableCell>
                  <TableCell align="right" sx={HIDE_XS}>Pagini</TableCell>
                  <TableCell align="right">Chunks</TableCell>
                  <TableCell sx={HIDE_XS}>
                    <Tooltip title="Ce parte din cuvintele PDF-ului a ajuns în textul extras. Sub 97%: verifică documentul.">
                      <span>Calitate</span>
                    </Tooltip>
                  </TableCell>
                  <TableCell sx={HIDE_XS}>Adăugat</TableCell>
                  <TableCell padding="checkbox" />
                </TableRow>
              </TableHead>
              <TableBody>
                {pageDocs.map((d) => <DocumentRow key={d.id} doc={d} onDelete={() => setToDelete(d)} />)}
                {filtered.length === 0 && (
                  <TableRow>
                    <TableCell colSpan={9} sx={{ py: 5, textAlign: 'center', borderBottom: 0 }}>
                      <Typography sx={{ fontWeight: 560 }}>Niciun document nu se potrivește</Typography>
                      <Button size="small" onClick={clearFilters} sx={{ mt: 1 }}>Șterge filtrele</Button>
                    </TableCell>
                  </TableRow>
                )}
              </TableBody>
            </Table>
          </TableContainer>
          <TablePagination
            component="div"
            count={docs.length}
            page={currentPage}
            rowsPerPage={rowsPerPage}
            rowsPerPageOptions={PAGE_SIZES}
            onPageChange={(_, p) => goToPage(p)}
            onRowsPerPageChange={(e) => { setRowsPerPage(Number(e.target.value)); goToPage(0) }}
            labelRowsPerPage="Pe pagină:"
            labelDisplayedRows={({ from, to, count }) => `${from}–${to} din ${count}`}
            getItemAriaLabel={(type) => PAGER_ARIA[type]}
            showFirstButton
            showLastButton
            sx={{ borderTop: 1, borderColor: 'divider' }}
          />
          </>
        )}
      </Paper>

      <DataAnalysis refresh={data} />

      <AddDocumentDialog
        open={adding}
        categories={data?.categories ?? []}
        docTypes={data?.doc_types ?? []}
        onClose={() => setAdding(false)}
        onAdded={onAdded}
      />

      <Dialog open={toDelete !== null} onClose={deleting ? undefined : () => setToDelete(null)} slotProps={{ paper: { sx: { borderRadius: '16px', backgroundImage: 'none' } } }}>
        <DialogTitle>Ștergi documentul?</DialogTitle>
        <DialogContent>
          <DialogContentText>
            „{toDelete?.title ?? toDelete?.uri}” va fi scos din baza de cunoștințe și din manifest
            {toDelete?.source_type === 'pdf' ? ', iar fișierul PDF va fi șters de pe disc' : ''}. Kemi nu va mai folosi informațiile din el.
          </DialogContentText>
        </DialogContent>
        <DialogActions sx={{ px: 3, pb: 2.5 }}>
          <Button color="inherit" onClick={() => setToDelete(null)} disabled={deleting}>Anulează</Button>
          <Button color="error" variant="contained" disableElevation onClick={confirmDelete} disabled={deleting}>
            {deleting ? 'Se șterge…' : 'Șterge'}
          </Button>
        </DialogActions>
      </Dialog>

      <Snackbar open={notice !== null} autoHideDuration={notice?.severity === 'success' ? 5000 : 9000} onClose={() => setNotice(null)} anchorOrigin={{ vertical: 'bottom', horizontal: 'center' }}>
        {notice ? <Alert severity={notice.severity} variant="filled" onClose={() => setNotice(null)}>{notice.text}</Alert> : undefined}
      </Snackbar>
    </Box>
  )
}

/** Scorul de calitate al extragerii: verde ≥ 97%, portocaliu 90–97%, roșu sub 90% sau pagini fără text. */
function QualityChip({ q }: { q?: ExtractionQuality | null }) {
  if (!q) return <Typography variant="caption" color="textDisabled">—</Typography>
  const pct = Math.round(q.coverage * 100)
  const color = q.empty_pages.length > 0 || q.coverage < 0.9 ? 'error' : q.coverage < 0.97 ? 'warning' : 'success'
  const problems = [
    q.low_pages.length > 0 && `text pierdut pe ${q.low_pages.length === 1 ? 'pagina' : 'paginile'} ${q.low_pages.join(', ')}`,
    q.empty_pages.length > 0 && `fără text (scanat?) pe ${q.empty_pages.length === 1 ? 'pagina' : 'paginile'} ${q.empty_pages.join(', ')}`,
  ].filter(Boolean).join('; ')
  return (
    <Tooltip title={problems ? `${pct}% din cuvinte extrase · ${problems}` : `${pct}% din cuvinte extrase`}>
      <Chip label={`${pct}%`} size="small" color={color} variant="outlined" sx={{ fontWeight: 560 }} />
    </Tooltip>
  )
}

function DocumentRow({ doc, onDelete }: { doc: DocumentInfo; onDelete: () => void }) {
  const isPdf = doc.source_type === 'pdf'
  const href = isPdf ? `/api/files/${doc.id}` : doc.source_url ?? doc.uri
  const Icon = isPdf ? PictureAsPdfOutlinedIcon : LanguageRoundedIcon
  const date = new Date(doc.ingested_at).toLocaleDateString('ro-RO', { day: 'numeric', month: 'short', year: 'numeric' })

  return (
    <TableRow hover>
      <TableCell sx={{ maxWidth: 380 }}>
        <Stack direction="row" spacing={1.25} sx={{ alignItems: 'center' }}>
          <Icon fontSize="small" sx={{ color: 'text.secondary', flexShrink: 0 }} titleAccess={isPdf ? 'PDF' : 'Pagină web'} />
          <Box sx={{ minWidth: 0 }}>
            <Link href={href} target="_blank" rel="noopener" underline="hover" color="inherit" sx={{ fontWeight: 560, display: 'block' }} noWrap title={doc.title ?? doc.uri}>
              {doc.title ?? doc.uri}
            </Link>
            {doc.vendor && <Typography variant="caption" color="textSecondary" noWrap component="div">{doc.vendor}</Typography>}
          </Box>
        </Stack>
      </TableCell>
      <TableCell>
        {doc.category
          ? <Chip label={doc.category} size="small" sx={{ bgcolor: ACCENT_TINT, color: 'primary.main', fontWeight: 560 }} />
          : <Typography variant="caption" color="textDisabled">—</Typography>}
      </TableCell>
      <TableCell sx={HIDE_XS}>{doc.doc_type?.replaceAll('_', ' ') ?? '—'}</TableCell>
      <TableCell sx={HIDE_XS}>{doc.language ?? '—'}</TableCell>
      <TableCell align="right" sx={HIDE_XS}>{doc.n_pages ?? '—'}</TableCell>
      <TableCell align="right">{doc.n_chunks}</TableCell>
      <TableCell sx={HIDE_XS}><QualityChip q={doc.quality} /></TableCell>
      <TableCell sx={{ ...HIDE_XS, whiteSpace: 'nowrap' }}>{date}</TableCell>
      <TableCell padding="checkbox">
        <Tooltip title="Șterge documentul">
          <IconButton size="small" onClick={onDelete} aria-label={`Șterge ${doc.title ?? doc.uri}`}>
            <DeleteOutlineRoundedIcon fontSize="small" />
          </IconButton>
        </Tooltip>
      </TableCell>
    </TableRow>
  )
}

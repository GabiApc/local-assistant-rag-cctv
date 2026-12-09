import { useState } from 'react'
import { useLocation, useNavigate } from 'react-router-dom'
import Badge from '@mui/material/Badge'
import Box from '@mui/material/Box'
import Divider from '@mui/material/Divider'
import IconButton from '@mui/material/IconButton'
import ListItemIcon from '@mui/material/ListItemIcon'
import ListItemText from '@mui/material/ListItemText'
import ListSubheader from '@mui/material/ListSubheader'
import Menu from '@mui/material/Menu'
import MenuItem from '@mui/material/MenuItem'
import Tooltip from '@mui/material/Tooltip'
import Typography from '@mui/material/Typography'
import { useColorScheme } from '@mui/material/styles'
import DarkModeOutlinedIcon from '@mui/icons-material/DarkModeOutlined'
import LightModeOutlinedIcon from '@mui/icons-material/LightModeOutlined'
import MenuRoundedIcon from '@mui/icons-material/MenuRounded'

import type { Health } from '../api.ts'
import { plural } from '../format.ts'
import { PAGES } from '../nav.tsx'
import { useHealth } from './useHealth.ts'

function StatusRow({ ok, label, detail }: { ok: boolean | null; label: string; detail?: string }) {
  return (
    <Box sx={{ display: 'flex', gap: 1.5, px: 2, py: 0.75, alignItems: 'flex-start' }}>
      <Box
        sx={{
          width: 8, height: 8, mt: '7px', borderRadius: '50%', flexShrink: 0,
          bgcolor: ok == null ? 'text.disabled' : ok ? 'success.main' : 'error.main',
        }}
      />
      <Box sx={{ minWidth: 0 }}>
        <Typography variant="body2">{label}</Typography>
        {detail && <Typography variant="caption" color="textSecondary" sx={{ display: 'block', overflowWrap: 'anywhere' }}>{detail}</Typography>}
      </Box>
    </Box>
  )
}

function ServiceStatus({ health, failed }: { health: Health | null; failed: boolean }) {
  if (failed) return <StatusRow ok={false} label="Serverul nu răspunde" detail="Pornește aplicația cu docker compose up -d" />
  if (!health) return <StatusRow ok={null} label="Verific serviciile…" />
  const { database: db, ollama } = health
  const model = (m?: { name: string; available: boolean }) =>
    m ? `${m.name}${m.available ? '' : ' lipsește: rulează ollama pull'}` : ollama.error
  return (
    <>
      <StatusRow
        ok={db.ok}
        label="Baza de date"
        detail={db.ok ? `${plural(db.documents ?? 0, 'document', 'documente')}, ${plural(db.chunks ?? 0, 'chunk', 'chunks')}` : db.error}
      />
      <StatusRow ok={!!ollama.llm_model?.available} label="Model de limbaj" detail={model(ollama.llm_model)} />
      <StatusRow ok={!!ollama.embed_model?.available} label="Model de embeddings" detail={model(ollama.embed_model)} />
    </>
  )
}

/** Butonul de meniu din dreapta sus: paginile de analiză, starea serviciilor și tema. */
export default function AppMenu() {
  const [anchor, setAnchor] = useState<HTMLElement | null>(null)
  const { health, failed, refresh, problem } = useHealth()
  const { mode, systemMode, setMode } = useColorScheme()
  const { pathname } = useLocation()
  const navigate = useNavigate()

  const dark = (mode === 'system' ? systemMode : mode) !== 'light'
  const close = () => setAnchor(null)
  const go = (path: string) => { close(); navigate(path) }

  return (
    <>
      <Tooltip title={problem ? 'Meniu: un serviciu nu funcționează' : 'Meniu'}>
        <IconButton
          aria-label="Meniu"
          aria-haspopup="menu"
          aria-expanded={anchor ? 'true' : undefined}
          onClick={(e) => { setAnchor(e.currentTarget); refresh() }}
        >
          <Badge variant="dot" color={failed ? 'error' : 'warning'} invisible={!problem} overlap="circular">
            <MenuRoundedIcon />
          </Badge>
        </IconButton>
      </Tooltip>

      <Menu
        anchorEl={anchor}
        open={!!anchor}
        onClose={close}
        anchorOrigin={{ vertical: 'bottom', horizontal: 'right' }}
        transformOrigin={{ vertical: 'top', horizontal: 'right' }}
        slotProps={{ paper: { sx: { width: 300, maxWidth: 'calc(100vw - 24px)', mt: 1 } } }}
      >
        {PAGES.map((p) => (
          <MenuItem key={p.path} selected={pathname === p.path} onClick={() => go(p.path)} sx={{ py: 1 }}>
            <ListItemIcon>{p.icon}</ListItemIcon>
            <ListItemText
              primary={p.label}
              secondary={p.description}
              slotProps={{ secondary: { variant: 'caption' } }}
            />
          </MenuItem>
        ))}

        <Divider />
        <ListSubheader sx={{ lineHeight: 2.5, bgcolor: 'transparent' }}>Stare servicii</ListSubheader>
        <ServiceStatus health={health} failed={failed} />

        <Divider />
        <MenuItem onClick={() => setMode(dark ? 'light' : 'dark')}>
          <ListItemIcon>{dark ? <LightModeOutlinedIcon fontSize="small" /> : <DarkModeOutlinedIcon fontSize="small" />}</ListItemIcon>
          <ListItemText primary={dark ? 'Treci la tema luminoasă' : 'Treci la tema întunecată'} />
        </MenuItem>
      </Menu>
    </>
  )
}

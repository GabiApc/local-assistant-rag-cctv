import { Link as RouterLink, useLocation } from 'react-router-dom'
import Box from '@mui/material/Box'
import Button from '@mui/material/Button'
import IconButton from '@mui/material/IconButton'
import Tooltip from '@mui/material/Tooltip'
import Typography from '@mui/material/Typography'
import useMediaQuery from '@mui/material/useMediaQuery'
import { useTheme } from '@mui/material/styles'
import AddCommentOutlinedIcon from '@mui/icons-material/AddCommentOutlined'
import HistoryRoundedIcon from '@mui/icons-material/HistoryRounded'

import { useChat } from '../chat/context.ts'
import { ACCENT_TINT } from '../theme.ts'
import { PAGES } from '../nav.tsx'
import AppMenu from './AppMenu.tsx'
import KemiAvatar from './KemiAvatar.tsx'

/**
 * Antetul: marca și numele (duc la chat), eticheta „Rulează local”, „Conversație nouă”, lista de conversații
 * (doar în chat) și meniul.
 */
export default function TopBar() {
  const { pathname } = useLocation()
  const { messages, newConversation, panelOpen, setPanelOpen, setDrawerOpen } = useChat()
  const wide = useMediaQuery(useTheme().breakpoints.up('md'), { noSsr: true })
  const onChat = pathname === '/chat'
  const page = PAGES.find((p) => p.path === pathname)

  return (
    <Box
      component="header"
      sx={{
        height: 64, flexShrink: 0, px: { xs: 2, sm: 3 }, display: 'flex', alignItems: 'center', gap: 1.5,
        borderBottom: 1, borderColor: 'divider',
      }}
    >
      <Box
        component={RouterLink}
        to="/chat"
        sx={{ display: 'flex', alignItems: 'center', gap: 1.25, color: 'text.primary', textDecoration: 'none', borderRadius: 1 }}
      >
        <KemiAvatar size={30} />
        <Typography variant="h6" component="span" noWrap>Kemi</Typography>
      </Box>
      {onChat ? (
        <Box
          component="span"
          title="Documentele, căutarea și modelul AI rulează pe acest calculator"
          sx={{
            display: { xs: 'none', sm: 'inline-block' }, px: 1, py: 0.25, borderRadius: 999,
            bgcolor: ACCENT_TINT, color: 'primary.main', fontSize: '0.75rem', fontWeight: 620,
          }}
        >
          Rulează local
        </Box>
      ) : (
        page && (
          <Typography color="textSecondary" noWrap sx={{ pl: 1.5, borderLeft: 1, borderColor: 'divider', lineHeight: 1.4 }}>
            {page.label}
          </Typography>
        )
      )}

      <Box sx={{ flexGrow: 1 }} />

      {onChat && messages.length > 0 && (
        <Button
          variant="outlined"
          color="inherit"
          onClick={newConversation}
          startIcon={<AddCommentOutlinedIcon />}
          aria-label="Conversație nouă"
          sx={{
            borderColor: 'divider', borderRadius: '10px', px: 1.5, minWidth: 0,
            '&:hover': { borderColor: 'text.disabled', bgcolor: 'action.hover' },
            '& .MuiButton-startIcon': { mr: { xs: 0, sm: 1 }, ml: { xs: 0, sm: -0.5 } },
          }}
        >
          <Box component="span" sx={{ display: { xs: 'none', sm: 'inline' } }}>Conversație nouă</Box>
        </Button>
      )}
      {/* pe ecrane mari lista e o coloană care se ascunde/arată; pe ecrane mici se deschide ca sertar */}
      {onChat && (
        <Tooltip title={wide ? (panelOpen ? 'Ascunde conversațiile' : 'Arată conversațiile') : 'Conversații'}>
          <IconButton
            aria-label={wide ? (panelOpen ? 'Ascunde conversațiile' : 'Arată conversațiile') : 'Conversații'}
            aria-expanded={wide ? panelOpen : undefined}
            onClick={() => (wide ? setPanelOpen(!panelOpen) : setDrawerOpen(true))}
            sx={{ color: wide && panelOpen ? 'text.primary' : 'text.secondary' }}
          >
            <HistoryRoundedIcon />
          </IconButton>
        </Tooltip>
      )}
      <AppMenu />
    </Box>
  )
}

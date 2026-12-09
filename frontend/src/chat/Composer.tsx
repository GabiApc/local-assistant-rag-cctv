import Box from '@mui/material/Box'
import IconButton from '@mui/material/IconButton'
import InputBase from '@mui/material/InputBase'
import Tooltip from '@mui/material/Tooltip'
import ArrowUpwardRoundedIcon from '@mui/icons-material/ArrowUpwardRounded'
import StopRoundedIcon from '@mui/icons-material/StopRounded'

import { ACCENT_TINT } from '../theme.ts'

interface Props {
  value: string
  onChange: (value: string) => void
  onSubmit: () => void
  onStop: () => void
  busy: boolean
}

/** Caseta în care scrii întrebarea: Enter trimite, Shift+Enter face rând nou. */
export default function Composer({ value, onChange, onSubmit, onStop, busy }: Props) {
  return (
    <Box
      sx={{
        display: 'flex', alignItems: 'flex-end', gap: 1,
        bgcolor: 'background.paper', border: 1, borderColor: 'divider', borderRadius: '16px',
        pl: 2, pr: 1, py: 1,
        boxShadow: '0 1px 2px rgba(16, 24, 40, 0.04), 0 4px 16px rgba(16, 24, 40, 0.04)',
        transition: 'border-color 150ms, box-shadow 150ms',
        '&:focus-within': { borderColor: 'primary.main', boxShadow: `0 0 0 4px ${ACCENT_TINT}` },
      }}
    >
      <InputBase
        autoFocus
        fullWidth
        multiline
        maxRows={8}
        placeholder="Scrie întrebarea ta…"
        value={value}
        onChange={(e) => onChange(e.target.value)}
        onKeyDown={(e) => {
          if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) { e.preventDefault(); onSubmit() }
        }}
        inputProps={{ 'aria-label': 'Întrebarea ta' }}
        sx={{ py: 0.75, fontSize: '1rem', lineHeight: 1.5 }}
      />
      {busy ? (
        <Tooltip title="Oprește răspunsul">
          <IconButton
            onClick={onStop}
            aria-label="Oprește răspunsul"
            sx={{ width: 38, height: 38, borderRadius: '10px', bgcolor: 'action.selected', '&:hover': { bgcolor: 'action.focus' } }}
          >
            <StopRoundedIcon fontSize="small" />
          </IconButton>
        </Tooltip>
      ) : (
        <IconButton
          onClick={onSubmit}
          disabled={!value.trim()}
          aria-label="Trimite întrebarea"
          sx={{
            width: 38, height: 38, borderRadius: '10px', bgcolor: 'primary.main', color: 'primary.contrastText',
            '&:hover': { bgcolor: 'primary.dark' },
            '&.Mui-disabled': { bgcolor: 'action.disabledBackground', color: 'action.disabled' },
          }}
        >
          <ArrowUpwardRoundedIcon fontSize="small" />
        </IconButton>
      )}
    </Box>
  )
}

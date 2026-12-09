import Box from '@mui/material/Box'

/**
 * Avatarul lui Kemi: o față simplă pe un pătrat în culoarea de accent, cu un ochi normal și unul care e obiectivul
 * unei camere. Folosit ca marcă în header și ca avatar lângă mesajele asistentului.
 * Același desen e și în public/favicon.svg.
 */
export default function KemiAvatar({ size = 32 }: { size?: number }) {
  return (
    <Box
      component="svg"
      viewBox="0 0 48 48"
      aria-hidden
      sx={{ width: size, height: size, flexShrink: 0, display: 'block', filter: 'drop-shadow(0 1px 1px rgba(16, 24, 40, 0.12))' }}
    >
      <rect width="48" height="48" rx="13.5" fill="var(--mui-palette-primary-main)" />
      <ellipse cx="16.5" cy="21" rx="2.9" ry="3.8" fill="#fff" />
      <circle cx="30.5" cy="21" r="6" fill="none" stroke="#fff" strokeWidth="3" />
      <circle cx="30.5" cy="21" r="2.4" fill="#fff" />
      <path d="M17 31 Q24 36.5 31 31" fill="none" stroke="#fff" strokeWidth="3" strokeLinecap="round" />
    </Box>
  )
}

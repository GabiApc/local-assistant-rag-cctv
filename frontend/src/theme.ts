import { createTheme } from '@mui/material/styles'

/*
 * Aspect: luminos și aerisit, panou alb pe fundal gri deschis, chenare fine, accent verde smarald
 * (verdele de „sistem armat / totul OK” din aplicațiile de securitate).
 * Tema întunecată rămâne disponibilă din meniu.
 */

export const FONT = '"Archivo Variable", "Segoe UI", system-ui, sans-serif'

/** Nuanța discretă a culorii de accent (iconițe, citări, etichete); urmează tema activă. */
export const ACCENT_TINT = 'rgba(var(--mui-palette-primary-mainChannel) / 0.12)'

export const theme = createTheme({
  cssVariables: { colorSchemeSelector: 'class' },
  colorSchemes: {
    light: {
      palette: {
        primary: { main: '#08805A', dark: '#066B4B', contrastText: '#FFFFFF' },   // ~5:1 pe alb
        secondary: { main: '#08805A', contrastText: '#FFFFFF' },
        error: { main: '#D93025' },
        success: { main: '#1E9E5A' },
        warning: { main: '#E8A317' },
        background: { default: '#EEF0F3', paper: '#FFFFFF' },
        text: { primary: '#111827', secondary: '#6B7280', disabled: '#A3AAB5' },
        divider: '#E7E9ED',
      },
    },
    dark: {
      palette: {
        primary: { main: '#34D399', dark: '#22B07E', contrastText: '#04241A' },
        secondary: { main: '#34D399', contrastText: '#04241A' },
        error: { main: '#FF6B5E' },
        success: { main: '#3DBE7A' },
        warning: { main: '#F2B64C' },
        background: { default: '#0B0D10', paper: '#15181D' },
        text: { primary: '#E8EAED', secondary: '#9AA3AE', disabled: '#5F6873' },
        divider: 'rgba(255, 255, 255, 0.08)',
      },
    },
  },
  shape: { borderRadius: 10 },
  typography: {
    fontFamily: FONT,
    h1: { fontWeight: 650, fontSize: '1.875rem', lineHeight: 1.2, letterSpacing: '-0.015em' },
    h6: { fontWeight: 650, fontSize: '1.125rem', letterSpacing: '-0.005em' },
    body1: { fontSize: '1rem', lineHeight: 1.6 },
    button: { textTransform: 'none', fontWeight: 560, letterSpacing: 0 },
    caption: { fontSize: '0.8125rem' },
  },
  components: {
    MuiCssBaseline: {
      styleOverrides: {
        body: { fontVariantNumeric: 'tabular-nums' },
        // fără ripple, focusul de la tastatură are nevoie de un contur vizibil
        '.Mui-focusVisible, a:focus-visible': {
          outline: '2px solid var(--mui-palette-primary-main)',
          outlineOffset: '2px',
        },
        '@media (prefers-reduced-motion: reduce)': {
          '*, *::before, *::after': {
            animationDuration: '0.01ms !important',
            animationIterationCount: '1 !important',
            transitionDuration: '0.01ms !important',
          },
        },
      },
    },
    MuiButtonBase: { defaultProps: { disableRipple: true } },
    MuiTooltip: { defaultProps: { arrow: true } },
    MuiMenuItem: {
      styleOverrides: {
        root: ({ theme }) => ({
          borderRadius: 8,
          margin: '0 6px',
          '&.Mui-selected, &.Mui-selected:hover, &.Mui-selected.Mui-focusVisible': {
            backgroundColor: theme.vars.palette.action.selected,
          },
          '&.Mui-selected .MuiListItemIcon-root': { color: theme.vars.palette.primary.main },
        }),
      },
    },
    MuiMenu: {
      styleOverrides: {
        paper: ({ theme }) => ({
          border: `1px solid ${theme.vars.palette.divider}`,
          borderRadius: 14,
          backgroundImage: 'none',
          boxShadow: '0 12px 32px rgba(16, 24, 40, 0.12)',
        }),
      },
    },
  },
})

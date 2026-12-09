import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import { BrowserRouter } from 'react-router-dom'
import CssBaseline from '@mui/material/CssBaseline'
import { ThemeProvider } from '@mui/material/styles'
import '@fontsource-variable/archivo/wdth.css'   // Archivo cu axele de greutate și lățime (inclus în build, merge offline)

import './index.css'
import App from './App.tsx'
import ChatProvider from './chat/ChatProvider.tsx'
import { theme } from './theme.ts'

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <ThemeProvider theme={theme} defaultMode="light">
      <CssBaseline />
      <BrowserRouter>
        {/* deasupra rutelor: conversația rămâne când schimbi pagina */}
        <ChatProvider>
          <App />
        </ChatProvider>
      </BrowserRouter>
    </ThemeProvider>
  </StrictMode>,
)

import { Navigate, Route, Routes } from 'react-router-dom'
import Box from '@mui/material/Box'

import TopBar from './components/TopBar.tsx'
import ChatPage from './pages/ChatPage.tsx'
import ClassifierPage from './pages/ClassifierPage.tsx'
import DataPage from './pages/DataPage.tsx'
import EvalPage from './pages/EvalPage.tsx'

export default function App() {
  return (
    // fundal gri deschis, aplicația într-un panou alb cu colțuri rotunjite (pe mobil: tot ecranul)
    <Box sx={{ height: '100dvh', p: { xs: 0, sm: 1.5 }, bgcolor: 'background.default' }}>
      <Box
        sx={{
          height: '100%', display: 'flex', flexDirection: 'column', overflow: 'hidden',
          bgcolor: 'background.paper',
          border: { xs: 0, sm: 1 }, borderColor: { sm: 'divider' },
          borderRadius: { xs: 0, sm: '20px' },
          boxShadow: { sm: '0 1px 3px rgba(16, 24, 40, 0.04)' },
        }}
      >
        <TopBar />
        {/* chat-ul își derulează singur mesajele; celelalte pagini se derulează aici */}
        <Box component="main" sx={{ flexGrow: 1, minHeight: 0, overflow: 'auto' }}>
          <Routes>
            <Route path="/" element={<Navigate to="/chat" replace />} />
            <Route path="/chat" element={<ChatPage />} />
            <Route path="/date" element={<DataPage />} />
            <Route path="/clasificator" element={<ClassifierPage />} />
            <Route path="/evaluare" element={<EvalPage />} />
            <Route path="*" element={<Navigate to="/chat" replace />} />
          </Routes>
        </Box>
      </Box>
    </Box>
  )
}

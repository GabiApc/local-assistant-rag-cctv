import ChatBubbleOutlineRoundedIcon from '@mui/icons-material/ChatBubbleOutlineRounded'
import CategoryOutlinedIcon from '@mui/icons-material/CategoryOutlined'
import FactCheckOutlinedIcon from '@mui/icons-material/FactCheckOutlined'
import TableChartOutlinedIcon from '@mui/icons-material/TableChartOutlined'

/** Paginile aplicației, așa cum apar în meniu. */
export const PAGES = [
  { path: '/chat', label: 'Chat', description: 'Întrebări despre documentație', icon: <ChatBubbleOutlineRoundedIcon fontSize="small" /> },
  { path: '/date', label: 'Date', description: 'Documentele și statisticile lor', icon: <TableChartOutlinedIcon fontSize="small" /> },
  { path: '/clasificator', label: 'Clasificator', description: 'Modelele care recunosc categoria', icon: <CategoryOutlinedIcon fontSize="small" /> },
  { path: '/evaluare', label: 'Evaluare RAG', description: 'Cât de bine caută și răspunde', icon: <FactCheckOutlinedIcon fontSize="small" /> },
]

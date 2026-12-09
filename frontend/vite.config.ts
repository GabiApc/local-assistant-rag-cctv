import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// În dezvoltare (npm run dev), cererile /api merg la backend-ul din Docker.
// În producție, același rol îl are nginx (vezi nginx.conf).
export default defineConfig({
  plugins: [react()],
  server: {
    proxy: {
      '/api': 'http://localhost:8000',
    },
  },
})

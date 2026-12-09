import { useCallback, useEffect, useState } from 'react'

import { getHealth, type Health } from '../api.ts'

/** Starea serviciilor (baza de date, Ollama), reverificată periodic. */
export function useHealth(intervalMs = 30000) {
  const [health, setHealth] = useState<Health | null>(null)
  const [failed, setFailed] = useState(false)

  const refresh = useCallback(() => {
    getHealth()
      .then((h) => { setHealth(h); setFailed(false) })
      .catch(() => setFailed(true))
  }, [])

  useEffect(() => {
    refresh()
    const id = setInterval(refresh, intervalMs)
    return () => clearInterval(id)
  }, [refresh, intervalMs])

  return { health, failed, refresh, problem: failed || health?.status === 'degraded' }
}

/** Plural românesc: „1 document”, „5 documente”, „20 de documente”. */
export function plural(n: number, one: string, many: string): string {
  if (n === 1) return `1 ${one}`
  const r = n % 100
  const de = n !== 0 && (r === 0 || r >= 20)
  return `${n.toLocaleString('ro-RO')} ${de ? 'de ' : ''}${many}`
}

/** Milisecunde → „1,4 s”. */
export function seconds(ms: number): string {
  return `${(ms / 1000).toLocaleString('ro-RO', { minimumFractionDigits: 1, maximumFractionDigits: 1 })} s`
}

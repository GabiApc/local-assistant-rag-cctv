import { useState } from 'react'
import Box from '@mui/material/Box'
import ButtonBase from '@mui/material/ButtonBase'
import IconButton from '@mui/material/IconButton'
import Tooltip from '@mui/material/Tooltip'
import Typography from '@mui/material/Typography'
import DeleteOutlineRoundedIcon from '@mui/icons-material/DeleteOutlineRounded'

import { useChat, type Conversation } from './context.ts'

/** Titlul din listă: prima întrebare, pe un rând. */
function title(c: Conversation): string {
  return c.messages.find((m) => m.role === 'user')?.content.replace(/\s+/g, ' ').trim() || 'Conversație nouă'
}

const DAY = 86_400_000

function period(t: number, now: Date): string {
  const today = new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime()
  if (t >= today) return 'Azi'
  if (t >= today - DAY) return 'Ieri'
  if (t >= today - 6 * DAY) return 'Ultimele 7 zile'
  return 'Mai vechi'
}

function when(t: number): string {
  return new Date(t).toLocaleString('ro-RO', { day: 'numeric', month: 'long', hour: '2-digit', minute: '2-digit' })
}

function Item({ label, hint, selected, onOpen, onDelete }: {
  label: string
  hint?: string
  selected: boolean
  onOpen: () => void
  onDelete?: () => void
}) {
  return (
    <Box component="li" sx={{ position: 'relative', '&:hover .del, &:focus-within .del': { opacity: 1 } }}>
      <ButtonBase
        onClick={onOpen}
        aria-current={selected ? 'true' : undefined}
        title={hint}
        sx={{
          display: 'flex', width: '100%', justifyContent: 'flex-start', textAlign: 'left',
          pl: 1.25, pr: onDelete ? 4.5 : 1.25, py: 0.875, borderRadius: '8px',
          bgcolor: selected ? 'action.selected' : 'transparent',
          '&:hover': { bgcolor: selected ? 'action.selected' : 'action.hover' },
        }}
      >
        <Typography variant="body2" noWrap sx={{ minWidth: 0, fontWeight: selected ? 560 : 400 }}>{label}</Typography>
      </ButtonBase>
      {onDelete && (
        <Tooltip title="Șterge conversația">
          <IconButton
            className="del"
            size="small"
            aria-label={`Șterge conversația „${label}”`}
            onClick={onDelete}
            sx={{
              position: 'absolute', right: 4, top: '50%', transform: 'translateY(-50%)',
              color: 'text.secondary', opacity: selected ? 1 : 0, transition: 'opacity 150ms',
              '@media (hover: none)': { opacity: 1 },
            }}
          >
            <DeleteOutlineRoundedIcon sx={{ fontSize: 18 }} />
          </IconButton>
        </Tooltip>
      )}
    </Box>
  )
}

/**
 * Conversațiile păstrate în browser, cele mai recente sus, grupate pe zile.
 * Ștergerea o face pagina (care arată și „Anulează”); aici doar o cerem.
 */
export default function ConversationList({ onDelete }: { onDelete: (id: string) => void }) {
  const { conversations, conversationId, openConversation } = useChat()
  const current = conversations.find((c) => c.id === conversationId)
  const [now] = useState(() => new Date())   // ziua de azi, pentru gruparea „Azi / Ieri” (lista se redesenează des)

  const groups: { label: string; items: Conversation[] }[] = []
  for (const c of conversations.filter((x) => x.messages.length > 0).sort((a, b) => b.updatedAt - a.updatedAt)) {
    const label = period(c.updatedAt, now)
    const last = groups[groups.length - 1]
    if (last?.label === label) last.items.push(c)
    else groups.push({ label, items: [c] })
  }

  return (
    <Box component="nav" aria-label="Conversații" sx={{ height: '100%', display: 'flex', flexDirection: 'column', minHeight: 0 }}>
      <Typography sx={{ px: 2.25, pt: 2, pb: 0.5, fontWeight: 620 }}>Conversații</Typography>

      <Box sx={{ flexGrow: 1, minHeight: 0, overflow: 'auto', px: 1, pb: 1.5 }}>
        {/* conversația nouă, încă fără întrebări, apare sus ca să se vadă unde ești */}
        {current && current.messages.length === 0 && (
          <Box component="ul" sx={{ listStyle: 'none', p: 0, m: 0, mt: 1 }}>
            <Item label="Conversație nouă" selected onOpen={() => openConversation(current.id)} />
          </Box>
        )}

        {groups.map((g) => (
          <Box key={g.label} sx={{ mt: 1.5 }}>
            <Typography variant="caption" color="textSecondary" component="h3" sx={{ px: 1.25, fontWeight: 600, m: 0 }}>
              {g.label}
            </Typography>
            <Box component="ul" sx={{ listStyle: 'none', p: 0, m: 0, mt: 0.25 }}>
              {g.items.map((c) => {
                const label = title(c)
                return (
                  <Item
                    key={c.id}
                    label={label}
                    hint={`${label}\n${when(c.updatedAt)}`}
                    selected={c.id === conversationId}
                    onOpen={() => openConversation(c.id)}
                    onDelete={() => onDelete(c.id)}
                  />
                )
              })}
            </Box>
          </Box>
        ))}

        {groups.length === 0 && (
          <Typography variant="body2" color="textSecondary" sx={{ px: 1.25, mt: 1.5 }}>
            Conversațiile tale apar aici, ca să te poți întoarce la ele.
          </Typography>
        )}
      </Box>

      <Typography variant="caption" color="textSecondary" sx={{ px: 2.25, py: 1.25, borderTop: 1, borderColor: 'divider' }}>
        Păstrate doar în acest browser.
      </Typography>
    </Box>
  )
}

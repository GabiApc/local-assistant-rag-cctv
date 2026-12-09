"""POST /api/messages/{id}/feedback: 👍 / 👎 pentru un răspuns al asistentului.

Corp: {"value": 1}  (bun),  {"value": -1}  (greșit),  {"value": null}  (anulează)
"""
from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from .. import history

router = APIRouter()


class Feedback(BaseModel):
    value: Literal[1, -1] | None


@router.post("/messages/{message_id}/feedback", status_code=204)
async def feedback(message_id: int, body: Feedback):
    if not await history.set_feedback(message_id, body.value):
        raise HTTPException(status_code=404, detail="Mesajul nu există")

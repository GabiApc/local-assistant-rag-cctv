"""GET /api/evaluation: rezultatele evaluării, pentru pagina Evaluare.

Rezultatele sunt calculate dinainte, de scripturi (nu la fiecare deschidere a paginii: căutarea pe
1.000 de întrebări și ~250 de răspunsuri ale LLM-ului durează minute):
  scripts/evaluare_cautare.py     -> reports/cautare/       (notebook-ul 03)
  scripts/evaluare_raspunsuri.py  -> reports/raspunsuri/    (notebook-ul 04)
  scripts/rezumat_evaluare.py     -> reports/evaluare.json  (ce citim aici)
GET /api/classifier: rezultatele clasificatorului (scripts/clasificator.py -> reports/clasificator/rezultate.json),
plus documentele necunoscute (scripts/documente_necunoscute.py -> reports/clasificator/necunoscute.json), dacă există.
"""
import json
from pathlib import Path

from fastapi import APIRouter, HTTPException

from ..config import settings

router = APIRouter()


@router.get("/evaluation")
async def evaluation():
    path = Path(settings.reports_dir) / "evaluare.json"
    if not path.exists():
        raise HTTPException(404, "Nu există încă rezultate. Rulează scripts/evaluare_cautare.py, "
                                 "scripts/evaluare_raspunsuri.py și scripts/rezumat_evaluare.py.")
    return json.loads(path.read_text(encoding="utf-8"))


@router.get("/classifier")
async def classifier_results():
    """Rezultatele clasificatorului de categorie, pentru pagina Clasificator (scripts/clasificator.py,
    notebook-ul 05): comparația modelelor, confusion matrix, testul pe întrebări, filtrul în căutare,
    documentele necunoscute."""
    folder = Path(settings.reports_dir) / "clasificator"
    path = folder / "rezultate.json"
    if not path.exists():
        raise HTTPException(404, "Nu există încă rezultate. Rulează scripts/clasificator.py.")
    out = json.loads(path.read_text(encoding="utf-8"))
    unknown = folder / "necunoscute.json"
    if unknown.exists():
        out["necunoscute"] = json.loads(unknown.read_text(encoding="utf-8"))
    return out

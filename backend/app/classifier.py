"""Clasificatorul de categorie în aplicație: propune categoria unui document nou (pagina Date → „Adaugă document”).

Modelul e antrenat și ales în notebooks/05_clasificator.ipynb (scripts/clasificator.py): Logistic Regression pe
embeddings bge-m3, antrenat pe textul chunk-urilor din fișele tehnice. Se salvează ca o matrice W și un vector b în
models/clasificator_categorie.json, deci aici e suficient numpy: p = softmax(W·x + b).

Categoria unui document = votul majoritar al chunk-urilor lui (201 din 202 fișe corecte în validare, pe familii de
produse nevăzute). În chat NU filtrăm după categorie: notebook-ul 05 (secțiunea 8) arată că filtrul nu ajută.

Documente necunoscute: softmax-ul alege mereu una dintre cele 4 categorii (example.com primea „camere” cu 0,99). De
aceea măsurăm și cât seamănă documentul cu datele de training: pentru fiecare chunk, cosinusul cu cel mai apropiat
chunk de training (models/clasificator_referinte.npy); scorul documentului = mediana. Sub prag
(models/clasificator_necunoscut.json, ales în scripts/documente_necunoscute.py astfel încât 99% din fișele cunoscute
să treacă), aplicația nu propune nicio categorie. Fără aceste fișiere, verificarea lipsește (known = None).
"""
import json
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import llm
from .config import settings

MODEL_FILE = "clasificator_categorie.json"
UNKNOWN_FILE = "clasificator_necunoscut.json"
EMBED_BATCH = 16


@lru_cache(maxsize=2)
def _load(path: str, mtime: float) -> dict:
    """Modelul din fișier; mtime face parte din cheie, ca un model reantrenat să fie citit din nou."""
    m = json.loads(Path(path).read_text(encoding="utf-8"))
    return {**m, "W": np.asarray(m["W"], dtype=np.float32), "b": np.asarray(m["b"], dtype=np.float32)}


def model() -> dict | None:
    path = Path(settings.models_dir) / MODEL_FILE
    return _load(str(path), path.stat().st_mtime) if path.exists() else None


@lru_cache(maxsize=2)
def _load_unknown(path: str, mtime: float, ref_mtime: float) -> dict:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    return {**d, "R": np.load(Path(path).parent / d["referinte"]).astype(np.float32)}


def unknown_detector() -> dict | None:
    """Pragul și vectorii de referință pentru documentele necunoscute; None dacă lipsesc (verificarea se sare)."""
    path = Path(settings.models_dir) / UNKNOWN_FILE
    if not path.exists():
        return None
    d = json.loads(path.read_text(encoding="utf-8"))
    ref = path.parent / (d.get("referinte") or "")
    if d.get("semnal") != "vecin" or not ref.is_file():
        return None
    return _load_unknown(str(path), path.stat().st_mtime, ref.stat().st_mtime)


def _unit(vectors: np.ndarray) -> np.ndarray:
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)   # ca la training: vectori de lungime 1


def probabilities(m: dict, vectors: np.ndarray) -> np.ndarray:
    """Probabilitatea fiecărei categorii, pentru fiecare vector (un rând pe vector)."""
    z = _unit(vectors) @ m["W"].T + m["b"]
    z = np.exp(z - z.max(axis=1, keepdims=True))
    return z / z.sum(axis=1, keepdims=True)


def similarity(d: dict, vectors: np.ndarray) -> float:
    """Cât seamănă un document cu chunk-urile de training: mediana, pe chunk-urile lui, a cosinusului cu cea mai apropiată."""
    return float(np.median((_unit(vectors) @ d["R"].T).max(axis=1)))


async def suggest(texts: list[str]) -> dict:
    """Categoria propusă pentru un document, din textele chunk-urilor lui (fără context, ca la training)."""
    m = model()
    if m is None:
        raise RuntimeError("lipsește modelul: rulează scripts/clasificator.py (models/clasificator_categorie.json)")
    if m["embedding_model"].split(":")[0] != settings.embed_model.split(":")[0]:
        raise RuntimeError(f"modelul e antrenat pe {m['embedding_model']}, aplicația folosește {settings.embed_model}")
    vectors = []
    for i in range(0, len(texts), EMBED_BATCH):
        vectors += await llm.embed(texts[i:i + EMBED_BATCH])
    vectors = np.asarray(vectors, dtype=np.float32)
    p = probabilities(m, vectors)
    classes = m["clase"]
    votes = Counter(classes[i] for i in p.argmax(axis=1))
    mean = p.mean(axis=0)
    # la egalitate de voturi decide probabilitatea medie
    category = max(votes, key=lambda c: (votes[c], mean[classes.index(c)]))
    d = unknown_detector()
    sim = similarity(d, vectors) if d else None
    return {
        "category": category,
        "votes": {c: votes.get(c, 0) for c in classes},
        "chunks": len(texts),
        "share": votes[category] / len(texts),
        "probabilities": {c: round(float(v), 4) for c, v in zip(classes, mean)},
        "classes": classes,
        # False: documentul nu seamănă cu fișele de training, deci categoria de mai sus nu e de încredere
        "similarity": round(sim, 4) if sim is not None else None,
        "threshold": d["prag"] if d else None,
        "known": (sim >= d["prag"]) if d else None,
    }

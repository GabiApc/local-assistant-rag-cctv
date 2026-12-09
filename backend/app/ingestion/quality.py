"""Verificări automate pentru documentele noi: limba textului și calitatea extragerii.

Rezultatele ajung în baza de date (documents.language, documents.metadata["quality"]) și în
pagina „Date”, ca documentele cu probleme (PDF scanat, șablon neobișnuit) să fie ușor de găsit.
"""
import re

# cuvinte foarte frecvente, care apar în aproape orice text din limba respectivă
RO_WORDS = {"și", "de", "la", "cu", "pentru", "în", "din", "pe", "este", "sau", "care", "nu",
            "un", "o", "ale", "al", "prin", "până", "mai", "se", "fără", "canale", "suportă"}
EN_WORDS = {"the", "and", "of", "to", "for", "with", "on", "is", "or", "by", "supports",
            "support", "from", "which", "be", "are", "up", "this", "that"}
RO_LETTERS = re.compile(r"[ăâîșşțţ]")
# litere care nu există în română sau engleză (portugheză, spaniolă, franceză...): printre fișele
# de pe KMW au apărut și fișe Dahua în portugheză
OTHER_LETTERS = re.compile(r"[ãõçáéíóúêôàèñü]")
OTHER_WORDS = {"para", "com", "em", "não", "uma", "até", "do", "da", "dos", "das", "ou", "são",
               "el", "los", "las", "con", "por", "les", "des", "avec", "pour", "und", "mit", "der"}


def detect_language(text: str) -> str | None:
    """'ro', 'en', 'alta' (altă limbă) sau None (prea puțin text ca să decidem).

    Numărăm cuvintele frecvente din fiecare limbă; diacriticele contează în plus
    (o fișă tehnică în engleză nu are „ă”, „ș”, „ț”).
    """
    text = text.lower()
    words = re.findall(r"[a-zăâîșşțţãõçáéíóúêôàèñü]+", text)
    if len(words) < 30:
        return None
    ro = sum(w in RO_WORDS for w in words) + len(RO_LETTERS.findall(text)) / 2
    en = sum(w in EN_WORDS for w in words)
    other = sum(w in OTHER_WORDS for w in words) + len(OTHER_LETTERS.findall(text)) / 2
    if other > max(ro, en):
        return "alta"
    if ro + en < 3:
        return None
    return "ro" if ro > en else "en"


def summarize(page_scores: list[tuple[int, float, int]], low: float = 0.9,
              min_words: int = 20) -> dict:
    """Scorul unui document din scorurile paginilor: (pagina, acoperire, cuvinte în PDF).

    - coverage: media acoperirii, ponderată cu numărul de cuvinte al paginii
    - low_pages: pagini din care s-a pierdut mai mult de 10% din text
    - empty_pages: pagini aproape fără text în PDF (probabil scanate: ar avea nevoie de OCR)
    """
    total = sum(w for _, _, w in page_scores)
    coverage = sum(c * w for _, c, w in page_scores) / total if total else 0.0
    return {
        "coverage": round(coverage, 3),
        "low_pages": [p for p, c, w in page_scores if w >= min_words and c < low],
        "empty_pages": [p for p, _, w in page_scores if w < min_words],
    }

import fitz  # PyMuPDF
import regex as re
from typing import List, Dict

PREGNANCY_KEYS = re.compile(r"\b(gebelik|hamilelik|hamile|laktasyon|emzirme|pregnancy)\b", re.I)
TRIMESTER_KEYS = re.compile(r"\b(1\.|2\.|3\.|ilk|birinci|ikinci|üçüncü)\s*trimester\b", re.I)

def extract_pregnancy_sentences(pdf_path: str) -> List[Dict]:
    """PDF'i tarar; hamilelik/laktasyon ile ilgili cümleleri döndürür.
    Dönen her öge: {page, text}
    """
    doc = fitz.open(pdf_path)
    hits: List[Dict] = []

    for pno in range(len(doc)):
        page = doc[pno]
        text = page.get_text() or ""
        if not (PREGNANCY_KEYS.search(text) or TRIMESTER_KEYS.search(text)):
            continue
        sentences = re.split(r"(?<=[\.!?])\s+", text)
        for s in sentences:
            s_clean = s.strip()
            if not s_clean:
                continue
            if PREGNANCY_KEYS.search(s_clean) or TRIMESTER_KEYS.search(s_clean):
                hits.append({"page": pno + 1, "text": s_clean})

    return hits

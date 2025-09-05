import regex as re
from typing import Dict, List


NAME_PAT = re.compile(r"\b(?:ilac(?:\u0131|\u0131n)?\s*ad[\u0131i]|drug\s*name|brand\s*name|adı|isim)[:\-\s]*([A-Z0-9][A-Za-z0-9\-\s]{1,60})", re.I)
COMPO_PAT = re.compile(r"\b(?:etken\s*madde|active\s*ingredient|composition|bile\u015Fim[i])[:\-\s]*([\p{L}\p{N},\s\-\/\(\)]+)", re.I)

# crude token pattern for ingredient names (words with letters, allow hyphens)
ING_TOKEN = re.compile(r"[\p{L}][\p{L}\-]{2,}")

STOP_WORDS = {"ve", "ile", "and", "or", "tablet", "capsule", "mg", "ml", "sodyum", "sodium", "hidroklorür", "hcl", "monohydrate", "coated", "film"}


def _normalize_token(t: str) -> str:
    t = (t or "").strip().lower()
    return t


def extract_drug_metadata(text: str) -> Dict:
    name = None
    mname = NAME_PAT.search(text)
    if mname:
        name = mname.group(1).strip()

    ingredients: List[str] = []
    for m in COMPO_PAT.finditer(text):
        chunk = m.group(1) or ""
        for tok in ING_TOKEN.findall(chunk):
            nt = _normalize_token(tok)
            if len(nt) < 3 or nt in STOP_WORDS:
                continue
            ingredients.append(nt)

    # de-dup while preserving order
    seen = set()
    uniq: List[str] = []
    for it in ingredients:
        if it not in seen:
            seen.add(it)
            uniq.append(it)

    return {"name": name, "ingredients": uniq}


INTERACT_KEYS = re.compile(r"\b(interact(?:ion)?s?|avoid|contraindicat(?:ed|ion)|together|birlikte\s*kullan(\u0131)?lmaz|etkile\u015Fim|kaç[\u0131i]n\u0131lmal[\u0131i]d[\u0131i]r)\b", re.I)


def find_interaction_evidence(sentences: List[Dict], other_terms: List[str]) -> List[Dict]:
    out: List[Dict] = []
    if not sentences or not other_terms:
        return out
    lowered_terms = [t.lower() for t in other_terms if t]
    for s in sentences:
        t = (s.get("text") or "").lower()
        if not INTERACT_KEYS.search(t):
            continue
        if any(term in t for term in lowered_terms):
            out.append(s)
    return out




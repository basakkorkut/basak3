import re
from typing import Optional, Dict
from .intent import classify_intent

TRIMESTER_PAT = re.compile(
    r"\b((?:1|2|3)\.?|ilk|birinci|ikinci|üçüncü|first|second|third|1st|2nd|3rd)\s*trimester\b|\btrimester\s*(1|2|3|1st|2nd|3rd)\b|\b(in\s+my\s+(first|second|third)\s*trimester)\b",
    re.I,
)
PREGNANT_WORDS = re.compile(
    r"\b(hamile(?:yim)?|gebe(?:yim)?|gebelik|pregnan(?:t)?|expecting|with\s+child|with\s+a\s+baby|have\s+a\s*baby\s+in\s+my\s+wom?b|carrying\s+a\s*baby)\b",
    re.I,
)
ABOUT_TO_DELIVER = re.compile(r"\b(doğum\s+yapmak\s+üzere|doğum\s+yakın|about\s+to\s+deliver)\b", re.I)
TRYING_TO_CONCEIVE = re.compile(
    r"\b(hamile\s+kal(?:mayı|mak)\s*(?:isteyen|planlayan|düşünen)|gebelik\s*planlayan|trying\s+to\s+conceive|ttc|want\s+to\s+get\s+pregnant|planning\s+pregnancy)\b",
    re.I,
)
NEGATION = re.compile(r"\b(değil(?:im|sin)?|değilim|not\s+pregnant|not|no|nope|de\s*n\s*ğil)\b", re.I)

NUM_MAP = {
    "ilk": 1, "birinci": 1,
    "ikinci": 2,
    "üçüncü": 3,
}

def _normalize_trimester(m: str) -> Optional[int]:
    m = m.lower().strip(" .")
    if m in NUM_MAP:
        return NUM_MAP[m]
    if m and m[0] in {"1", "2", "3"}:
        return int(m[0])
    return None

def parse_user_profile(text: str) -> Dict:
    text = text.strip()
    status = None
    trimester = None
    about_to = False

    # 1) Zero-shot intent first
    intent = classify_intent(text)
    if intent.get("score", 0) >= 0.60:
        if intent["label"] == "pregnant":
            status = "pregnant"
        elif intent["label"] == "not_pregnant":
            status = "not_pregnant"
        elif intent["label"] == "trying_to_conceive":
            status = "trying_to_conceive"
        else:
            status = None

    has_pregnant_word = bool(PREGNANT_WORDS.search(text))
    has_negation = bool(NEGATION.search(text))

    # 2) Fallback regex when low confidence
    if status is None:
        if has_pregnant_word and has_negation:
            status = "not_pregnant"
        elif has_pregnant_word:
            status = "pregnant"
        elif TRYING_TO_CONCEIVE.search(text):
            status = "trying_to_conceive"
    if ABOUT_TO_DELIVER.search(text):
        about_to = True
        status = status or "pregnant"

    m = TRIMESTER_PAT.search(text)
    if m:
        # try to find the first non-empty group among possible alternations
        for gi in range(1, 5):
            try:
                g = m.group(gi)
            except IndexError:
                g = None
            if g:
                trimester = _normalize_trimester(g)
                break

    return {
        "status": status,                 # "pregnant" | "trying_to_conceive" | None
        "trimester": trimester,           # 1|2|3|None
        "about_to_deliver": about_to,
        "raw": text,
    }

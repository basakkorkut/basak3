import regex as re
from typing import Dict

NEGATIVE = re.compile(r"\b(kontrendike(?:dir)?|kullanılmamalıdır|önerilmez|kaçınılmalıdır|yasaktır)\b", re.I)
CAUTION = re.compile(r"\b(dikkat(?:le)?\s*kullanılmalı|doktor\s+kontrolünde|risk\s*\/\s*fayda|temkinli)\b", re.I)

TRI_FIRST = re.compile(r"\b(ilk|birinci|1\.)\s*trimester\b", re.I)
TRI_SECOND = re.compile(r"\b(ikinci|2\.)\s*trimester\b", re.I)
TRI_THIRD = re.compile(r"\b(üçüncü|3\.)\s*trimester\b", re.I)

TRYING = re.compile(r"\b(gebelik\s+planlayan|hamile\s+kalmayı\s*(?:isteyen|planlayan|düşünen))\b", re.I)

def categorize_sentence(s: str) -> Dict:
    """Cümleyi etiketlere çevir."""
    label = "no_info"
    trimester = None
    for_trying = False
    strength = 0

    if NEGATIVE.search(s):
        label = "avoid"
        strength = 2
        if "kontrendike" in NEGATIVE.search(s).group(0).lower():
            label = "contraindicated"
            strength = 3
    elif CAUTION.search(s):
        label = "caution"
        strength = 1

    if TRI_FIRST.search(s):
        trimester = 1
    elif TRI_SECOND.search(s):
        trimester = 2
    elif TRI_THIRD.search(s):
        trimester = 3

    if TRYING.search(s):
        for_trying = True
        if label == "no_info":
            label = "avoid"
            strength = 2

    return {"label": label, "trimester": trimester, "for_trying": for_trying, "strength": strength}

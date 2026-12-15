"""Hebrew transcript normalization, used the same way for training and scoring.

norm(): NFKC, strip niqqud and punctuation, drop fillers, fix known typos and spelling variants.
"""

import re, unicodedata

TYPOS = {                 # exact-word fixes, applied after punctuation is stripped
    "תהתקשר": "תתקשר",
    "אחרכך": "אחר כך",
    "בשלילישי": "בשלישי",
    "מתגעג": "מתגעגע",    # truncated word; keeps tokenization consistent
}
VARIANTS = {              # variant -> canonical (follows the majority spelling in your labels)
    "אימא": "אמא",
    "שנייה": "שניה",
    "אליך": "אלייך",
    "עליך": "עלייך",
    "אוקי": "אוקיי",
    "יאלה": "יאללה",
    "ואי": "וואי",
    "פיג'אמה": "פיג'מה",
}
FILLERS = {"אממ", "אמ", "אה", "אהה", "אההה", "המ", "ממ"}
TYPOS.update({"ניראה": "נראה"})
VARIANTS.update({"וורוד": "ורוד", "אימנו": "אמנו"})
_NIQQUD = re.compile(r"[\u0591-\u05C7]")
_PUNCT = re.compile(r"[^\w\s']")          # keeps letters, digits, whitespace, geresh


def norm(text: str) -> str:
    t = unicodedata.normalize("NFKC", text)
    t = _NIQQUD.sub("", t)
    t = (t.replace("׳", "'").replace("’", "'").replace("‘", "'")
          .replace("־", " "))
    t = _PUNCT.sub(" ", t)                # commas, ?, ", newlines, etc.
    out = []
    for w in t.split():                   # split() also removes the leading space / \n
        w = w.strip("'")
        if not w or w in FILLERS:
            continue
        w = TYPOS.get(w, w)
        w = VARIANTS.get(w, w)
        out.append(w)
    return " ".join(out)

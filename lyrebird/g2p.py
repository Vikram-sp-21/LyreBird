"""From-scratch English text normalization and Grapheme-to-Phoneme (G2P) converter.

Produces ARPAbet-like phoneme tokens with stress markers (0/1/2), word breaks,
and punctuation pause markers. Zero external libraries or dictionaries.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Tuple

# Full inventory of phonemes used by the neural acoustic model & vocoder.
PHONEMES: List[str] = [
    "SIL",  # silence / phrase pause
    "SP",   # short word boundary pause
    # Vowels (15)
    "AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY", "IH", "IY", "OW", "OY", "UH", "UW",
    # Consonants (24)
    "B", "CH", "D", "DH", "F", "G", "HH", "JH", "K", "L", "M", "N", "NG",
    "P", "R", "S", "SH", "T", "TH", "V", "W", "Y", "Z", "ZH",
]

PHONEME_TO_ID: Dict[str, int] = {p: i for i, p in enumerate(PHONEMES)}
VOWELS = {"AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY", "IH", "IY", "OW", "OY", "UH", "UW"}
VOICED_CONSONANTS = {"B", "D", "DH", "G", "JH", "L", "M", "N", "NG", "R", "V", "W", "Y", "Z", "ZH"}
FRICATIVES = {"F", "S", "SH", "TH", "HH", "V", "Z", "ZH", "DH"}
STOPS = {"P", "T", "K", "B", "D", "G"}
AFFRICATES = {"CH", "JH"}
NASALS = {"M", "N", "NG"}
LIQUIDS_GLIDES = {"L", "R", "W", "Y"}


@dataclass
class PhonemeToken:
    """Single phoneme token with prosodic context."""

    symbol: str          # e.g. "IY", "S", "SIL"
    stress: int = 0      # 0=unstressed, 1=primary, 2=secondary
    word_pos: float = 0.0    # 0.0 (start) .. 1.0 (end) within word
    phrase_pos: float = 0.0  # 0.0 (start) .. 1.0 (end) within phrase
    phrase_type: str = "."   # ".", "?", "!", ","
    pause_ms: float = 0.0    # explicit pause duration if SIL/SP


# Built-in core English lexicon for accurate pronunciation of common words.
LEXICON: Dict[str, str] = {
    # Pronouns / function words
    "i": "AY1", "i'm": "AY1 M", "i've": "AY1 V", "i'll": "AY1 L", "i'd": "AY1 D",
    "you": "Y UW1", "you're": "Y UH1 R", "you've": "Y UW1 V", "you'll": "Y UW1 L",
    "your": "Y AO1 R", "yours": "Y AO1 R Z", "yourself": "Y ER0 S EH1 L F",
    "he": "HH IY1", "she": "SH IY1", "it": "IH1 T", "it's": "IH1 T S", "its": "IH1 T S",
    "we": "W IY1", "we're": "W IY1 R", "they": "DH EY1", "they're": "DH EH1 R",
    "their": "DH EH1 R", "there": "DH EH1 R", "them": "DH EH1 M", "then": "DH EH1 N",
    "this": "DH IH1 S", "that": "DH AE1 T", "that's": "DH AE1 T S",
    "these": "DH IY1 Z", "those": "DH OW1 Z", "the": "DH AH0", "a": "AH0", "an": "AE1 N",
    "and": "AE1 N D", "or": "AO1 R", "but": "B AH1 T", "if": "IH1 F", "so": "S OW1",
    "in": "IH1 N", "on": "AA1 N", "at": "AE1 T", "to": "T UW1", "too": "T UW1", "two": "T UW1",
    "of": "AH1 V", "off": "AO1 F", "for": "F AO1 R", "from": "F R AH1 M", "with": "W IH1 DH",
    "by": "B AY1", "as": "AE1 Z", "is": "IH1 Z", "am": "AE1 M", "are": "AA1 R",
    "was": "W AA1 Z", "were": "W ER1", "be": "B IY1", "been": "B IH1 N", "being": "B IY1 IH0 NG",
    "have": "HH AE1 V", "has": "HH AE1 Z", "had": "HH AE1 D",
    "do": "D UW1", "does": "D AH1 Z", "did": "D IH1 D", "done": "D AH1 N",
    "don't": "D OW1 N T", "doesn't": "D AH1 Z AH0 N T", "didn't": "D IH1 D AH0 N T",
    "can": "K AE1 N", "can't": "K AE1 N T", "cannot": "K AE1 N AA0 T",
    "could": "K UH1 D", "would": "W UH1 D", "should": "SH UH1 D",
    "will": "W IH1 L", "won't": "W OW1 N T", "not": "N AA1 T", "no": "N OW1", "yes": "Y EH1 S",
    "my": "M AY1", "me": "M IY1", "our": "AW1 ER0", "us": "AH1 S", "his": "HH IH1 Z",
    "her": "HH ER1", "him": "HH IH1 M", "who": "HH UW1", "what": "W AA1 T",
    "where": "W EH1 R", "when": "W EH1 N", "why": "W AY1", "how": "HH AW1",
    "which": "W IH1 CH", "all": "AO1 L", "some": "S AH1 M", "any": "EH1 N IY0",
    "many": "M EH1 N IY0", "much": "M AH1 CH", "more": "M AO1 R", "most": "M OW1 S T",
    "very": "V EH1 R IY0", "just": "JH AH1 S T", "also": "AO1 L S OW0", "only": "OW1 N L IY0",
    "now": "N AW1", "here": "HH IH1 R", "out": "AW1 T", "up": "AH1 P", "down": "D AW1 N",
    "over": "OW1 V ER0", "under": "AH1 N D ER0", "into": "IH1 N T UW0", "about": "AH0 B AW1 T",
    "after": "AE1 F T ER0", "before": "B IH0 F AO1 R", "between": "B IH0 T W IY1 N",
    "through": "TH R UW1", "because": "B IH0 K AO1 Z", "while": "W AY1 L",
    "one": "W AH1 N", "once": "W AH1 N S", "three": "TH R IY1", "four": "F AO1 R",
    "five": "F AY1 V", "six": "S IH1 K S", "seven": "S EH1 V AH0 N", "eight": "EY1 T",
    "nine": "N AY1 N", "ten": "T EH1 N", "zero": "Z IH1 R OW0",
    "eleven": "IH0 L EH1 V AH0 N", "twelve": "T W EH1 L V", "thirteen": "TH ER1 T IY1 N",
    "twenty": "T W EH1 N T IY0", "thirty": "TH ER1 T IY0", "forty": "F AO1 R T IY0",
    "fifty": "F IH1 F T IY0", "sixty": "S IH1 K S T IY0", "seventy": "S EH1 V AH0 N T IY0",
    "eighty": "EY1 T IY0", "ninety": "N AY1 N T IY0", "hundred": "HH AH1 N D R AH0 D",
    "thousand": "TH AW1 Z AH0 N D", "million": "M IH1 L Y AH0 N",
    # Greetings & everyday speech
    "hello": "HH AH0 L OW1", "hi": "HH AY1", "hey": "HH EY1", "welcome": "W EH1 L K AH0 M",
    "good": "G UH1 D", "great": "G R EY1 T", "nice": "N AY1 S", "fine": "F AY1 N",
    "morning": "M AO1 R N IH0 NG", "afternoon": "AE2 F T ER0 N UW1 N",
    "evening": "IY1 V N IH0 NG", "night": "N AY1 T", "day": "D EY1", "today": "T AH0 D EY1",
    "tomorrow": "T AH0 M AA1 R OW0", "time": "T AY1 M", "year": "Y IH1 R",
    "please": "P L IY1 Z", "thank": "TH AE1 NG K", "thanks": "TH AE1 NG K S",
    "sorry": "S AA1 R IY0", "love": "L AH1 V", "like": "L AY1 K", "make": "M EY1 K",
    "know": "N OW1", "think": "TH IH1 NG K", "say": "S EY1", "said": "S EH1 D",
    "see": "S IY1", "hear": "HH IH1 R", "heard": "HH ER1 D", "listen": "L IH1 S AH0 N",
    "speak": "S P IY1 K", "speaking": "S P IY1 K IH0 NG", "speech": "S P IY1 CH",
    "talk": "T AO1 K", "talking": "T AO1 K IH0 NG", "tell": "T EH1 L",
    "work": "W ER1 K", "works": "W ER1 K S", "working": "W ER1 K IH0 NG",
    "use": "Y UW1 Z", "used": "Y UW1 Z D", "using": "Y UW1 Z IH0 NG",
    "give": "G IH1 V", "take": "T EY1 K", "come": "K AH1 M", "go": "G OW1",
    "get": "G EH1 T", "want": "W AA1 N T", "need": "N IY1 D", "try": "T R AY1",
    "find": "F AY1 N D", "help": "HH EH1 L P", "play": "P L EY1", "read": "R IY1 D",
    "write": "R AY1 T", "run": "R AH1 N", "start": "S T AA1 R T", "stop": "S T AA1 P",
    "people": "P IY1 P AH0 L", "world": "W ER1 L D", "life": "L AY1 F",
    "friend": "F R EH1 N D", "name": "N EY1 M", "home": "HH OW1 M",
    "new": "N UW1", "old": "OW1 L D", "first": "F ER1 S T", "last": "L AE1 S T",
    "long": "L AO1 NG", "short": "SH AO1 R T", "high": "HH AY1", "low": "L OW1",
    "big": "B IH1 G", "small": "S M AO1 L", "fast": "F AE1 S T", "slow": "S L OW1",
    "clear": "K L IH1 R", "clean": "K L IY1 N", "smooth": "S M UW1 DH",
    "warm": "W AO1 R M", "bright": "B R AY1 T", "deep": "D IY1 P", "soft": "S AO1 F T",
    "real": "R IY1 L", "true": "T R UW1", "right": "R AY1 T", "wrong": "R AO1 NG",
    "same": "S EY1 M", "other": "AH1 DH ER0", "every": "EH1 V ER0 IY0",
    "always": "AO1 L W EY0 Z", "never": "N EH1 V ER0", "again": "AH0 G EH1 N",
    "really": "R IY1 L IY0", "pretty": "P R IH1 T IY0", "happy": "HH AE1 P IY0",
    "ready": "R EH1 D IY0", "amazing": "AH0 M EY1 Z IH0 NG",
    "beautiful": "B Y UW1 T AH0 F AH0 L", "different": "D IH1 F ER0 AH0 N T",
    "something": "S AH1 M TH IH0 NG", "nothing": "N AH1 TH IH0 NG",
    "everything": "EH1 V R IY0 TH IH0 NG", "everyone": "EH1 V R IY0 W AH0 N",
    # Domain vocabulary: AI / Voice / Audio / LyreBird
    "lyrebird": "L AY1 ER0 B ER2 D", "ai": "EY1 AY1", "api": "EY1 P IY1 AY1",
    "voice": "V OY1 S", "voices": "V OY1 S IH0 Z", "vocal": "V OW1 K AH0 L",
    "vocals": "V OW1 K AH0 L Z", "pitch": "P IH1 CH", "tone": "T OW1 N",
    "sound": "S AW1 N D", "sounds": "S AW1 N D Z", "audio": "AO1 D IY0 OW0",
    "wave": "W EY1 V", "note": "N OW1 T", "notes": "N OW1 T S",
    "text": "T EH1 K S T", "word": "W ER1 D", "words": "W ER1 D Z",
    "model": "M AA1 D AH0 L", "models": "M AA1 D AH0 L Z",
    "neural": "N UH1 R AH0 L", "network": "N EH1 T W ER2 K",
    "scratch": "S K R AE1 CH", "built": "B IH1 L T", "build": "B IH1 L D",
    "create": "K R IY0 EY1 T", "created": "K R IY0 EY1 T AH0 D",
    "generate": "JH EH1 N ER0 EY2 T", "generated": "JH EH1 N ER0 EY2 T AH0 D",
    "synthesis": "S IH1 N TH AH0 S AH0 S", "synthesize": "S IH1 N TH AH0 S AY2 Z",
    "python": "P AY1 TH AA2 N", "pure": "P Y UH1 R", "zero": "Z IH1 R OW0",
    "external": "IH0 K S T ER1 N AH0 L", "library": "L AY1 B R EH2 R IY0",
    "libraries": "L AY1 B R EH2 R IY0 Z", "system": "S IH1 S T AH0 M",
    "formant": "F AO1 R M AH0 N T", "formants": "F AO1 R M AH0 N T S",
    "frequency": "F R IY1 K W AH0 N S IY0", "signal": "S IH1 G N AH0 L",
    "digital": "D IH1 JH IH0 T AH0 L", "human": "HH Y UW1 M AH0 N",
    "machine": "M AH0 SH IY1 N", "learning": "L ER1 N IH0 NG",
    "trained": "T R EY1 N D", "training": "T R EY1 N IH0 NG",
    "analyze": "AE1 N AH0 L AY2 Z", "analysis": "AH0 N AE1 L AH0 S IH0 S",
    "profile": "P R OW1 F AY2 L", "clone": "K L OW1 N", "cloned": "K L OW1 N D",
    "sample": "S AE1 M P AH0 L", "samples": "S AE1 M P AH0 L Z",
    "beginning": "B IH0 G IH1 N IH0 NG", "begin": "B IH0 G IH1 N",
    "test": "T EH1 S T", "testing": "T EH1 S T IH0 NG", "demo": "D EH1 M OW0",
    "music": "M Y UW1 Z IH0 K", "sing": "S IH1 NG", "singing": "S IH1 NG IH0 NG",
    "melody": "M EH1 L AH0 D IY0", "rhythm": "R IH1 DH AH0 M",
    "question": "K W EH1 S CH AH0 N", "answer": "AE1 N S ER0",
    "story": "S T AO1 R IY0", "sentence": "S EH1 N T AH0 N S",
    "future": "F Y UW1 CH ER0", "power": "P AW1 ER0", "magic": "M AE1 JH IH0 K",
    "light": "L AY1 T", "water": "W AO1 T ER0", "air": "EH1 R",
    "open": "OW1 P AH0 N", "close": "K L OW1 Z", "free": "F R IY1",
    "fast": "F AE1 S T", "quiet": "K W AY1 AH0 T", "loud": "L AW1 D",
    "gentle": "JH EH1 N T AH0 L", "natural": "N AE1 CH ER0 AH0 L",
    "original": "ER0 IH1 JH AH0 N AH0 L", "unique": "Y UW0 N IY1 K",
    "exact": "IH0 G Z AE1 K T", "match": "M AE1 CH", "matches": "M AE1 CH IH0 Z",
    "hear": "HH IH1 R", "difference": "D IH1 F ER0 AH0 N S",
    "between": "B IH0 T W IY1 N", "computer": "K AH0 M P Y UW1 T ER0",
}

ABBREVIATIONS: Dict[str, str] = {
    "mr.": "mister",
    "mrs.": "misses",
    "ms.": "miss",
    "dr.": "doctor",
    "st.": "street",
    "vs.": "versus",
    "etc.": "etcetera",
    "e.g.": "for example",
    "i.e.": "that is",
}

_ONES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
         "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
         "seventeen", "eighteen", "nineteen"]
_TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]


def _int_to_words(n: int) -> str:
    if n < 0:
        return "minus " + _int_to_words(-n)
    if n < 20:
        return _ONES[n]
    if n < 100:
        t, r = divmod(n, 10)
        return _TENS[t] + ("" if r == 0 else " " + _ONES[r])
    if n < 1000:
        h, r = divmod(n, 100)
        return _ONES[h] + " hundred" + ("" if r == 0 else " " + _int_to_words(r))
    if n < 1_000_000:
        th, r = divmod(n, 1000)
        return _int_to_words(th) + " thousand" + ("" if r == 0 else " " + _int_to_words(r))
    m, r = divmod(n, 1_000_000)
    return _int_to_words(m) + " million" + ("" if r == 0 else " " + _int_to_words(r))


def normalize_text(text: str) -> str:
    """Expand numbers, symbols, and common abbreviations to speakable English."""
    s = text.strip()
    s = s.replace("&", " and ").replace("%", " percent ").replace("+", " plus ")
    s = s.replace("$", " dollars ")
    for abbr, full in ABBREVIATIONS.items():
        s = re.sub(re.escape(abbr), full, s, flags=re.IGNORECASE)

    # Decimal numbers
    def repl_dec(m: re.Match[str]) -> str:
        whole = _int_to_words(int(m.group(1)))
        frac = " ".join(_ONES[int(d)] for d in m.group(2))
        return f"{whole} point {frac}"

    s = re.sub(r"\b(\d+)\.(\d+)\b", repl_dec, s)

    # Integers
    def repl_int(m: re.Match[str]) -> str:
        val = int(m.group(0))
        # Pronounce 19xx / 20xx years naturally when 4 digits
        if 1900 <= val <= 2099:
            hi, lo = divmod(val, 100)
            if lo == 0:
                return _int_to_words(hi) + " hundred"
            if lo < 10:
                return _int_to_words(hi) + " oh " + _ONES[lo]
            if val >= 2000 and val < 2010:
                return "two thousand " + _ONES[lo]
            return _int_to_words(hi) + " " + _int_to_words(lo)
        return _int_to_words(val)

    s = re.sub(r"\b\d+\b", repl_int, s)
    s = re.sub(r"[^a-zA-Z'.,!?;:\s-]", " ", s)
    s = s.replace("-", " ")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _rule_g2p(word: str) -> List[Tuple[str, int]]:
    """Rule-based English letter-to-phoneme fallback with simple stress assignment."""
    w = word.lower().strip("'")
    if not w:
        return []

    phones: List[str] = []
    i = 0
    n = len(w)

    # Detect silent-e pattern at word end (e.g. "make", "time", "hope")
    has_magic_e = n >= 3 and w.endswith("e") and w[-2] not in "aeiouy" and w[-3] in "aeiou"
    if has_magic_e and n >= 4 and w[-4] in "aeiou":
        has_magic_e = False

    # Common suffixes
    suffix_phones: List[str] = []
    stem_end = n
    for suf, sp in [
        ("tion", ["SH", "AH", "N"]),
        ("sion", ["ZH", "AH", "N"]),
        ("cious", ["SH", "AH", "S"]),
        ("tious", ["SH", "AH", "S"]),
        ("ment", ["M", "AH", "N", "T"]),
        ("ness", ["N", "AH", "S"]),
        ("able", ["AH", "B", "AH", "L"]),
        ("ible", ["AH", "B", "AH", "L"]),
        ("ing", ["IH", "NG"]),
        ("ous", ["AH", "S"]),
        ("ful", ["F", "UH", "L"]),
        ("less", ["L", "AH", "S"]),
        ("ly", ["L", "IY"]),
    ]:
        if w.endswith(suf) and len(w) > len(suf) + 1:
            suffix_phones = sp
            stem_end = n - len(suf)
            break

    while i < stem_end:
        rem = w[i:stem_end]
        ch = w[i]
        nxt = w[i + 1] if i + 1 < stem_end else ""
        prv = w[i - 1] if i > 0 else ""

        # Multi-letter rules (longest first)
        if rem.startswith("igh"):
            phones.append("AY")
            i += 3
            continue
        if rem.startswith("tch"):
            phones.append("CH")
            i += 3
            continue
        if rem.startswith("dge"):
            phones.append("JH")
            i += 3
            continue
        if rem.startswith("kn") and i == 0:
            phones.append("N")
            i += 2
            continue
        if rem.startswith("wr") and i == 0:
            phones.append("R")
            i += 2
            continue
        if rem.startswith("gn") and (i == 0 or i + 2 == stem_end):
            phones.append("N")
            i += 2
            continue
        if rem.startswith("mb") and i + 2 == stem_end:
            phones.append("M")
            i += 2
            continue
        if rem.startswith("sh"):
            phones.append("SH")
            i += 2
            continue
        if rem.startswith("ch"):
            phones.append("CH")
            i += 2
            continue
        if rem.startswith("th"):
            phones.append("DH" if (i == 0 and w in {"this", "that", "there", "these", "those", "them", "then"}) else "TH")
            i += 2
            continue
        if rem.startswith("ph"):
            phones.append("F")
            i += 2
            continue
        if rem.startswith("wh"):
            phones.append("W")
            i += 2
            continue
        if rem.startswith("ng"):
            phones.append("NG")
            i += 2
            continue
        if rem.startswith("ck"):
            phones.append("K")
            i += 2
            continue
        if rem.startswith("qu"):
            phones.extend(["K", "W"])
            i += 2
            continue

        # Vowel digraphs & r-colored vowels
        if rem.startswith("ee") or rem.startswith("ea"):
            phones.append("IY")
            i += 2
            continue
        if rem.startswith("oo"):
            phones.append("UW" if nxt != "k" else "UH")
            i += 2
            continue
        if rem.startswith("ou") or rem.startswith("ow"):
            phones.append("AW" if rem.startswith("ou") else "OW")
            i += 2
            continue
        if rem.startswith("ai") or rem.startswith("ay"):
            phones.append("EY")
            i += 2
            continue
        if rem.startswith("oi") or rem.startswith("oy"):
            phones.append("OY")
            i += 2
            continue
        if rem.startswith("au") or rem.startswith("aw"):
            phones.append("AO")
            i += 2
            continue
        if rem.startswith("oa"):
            phones.append("OW")
            i += 2
            continue
        if rem.startswith("ie"):
            phones.append("IY" if i + 2 < stem_end else "AY")
            i += 2
            continue
        if rem.startswith("ar"):
            phones.extend(["AA", "R"])
            i += 2
            continue
        if rem.startswith("er") or rem.startswith("ir") or rem.startswith("ur"):
            phones.append("ER")
            i += 2
            continue
        if rem.startswith("or"):
            phones.extend(["AO", "R"])
            i += 2
            continue

        # Skip duplicate consonants (e.g. "tt", "ll", "ss")
        if ch == nxt and ch not in "aeiou":
            i += 1
            continue

        # Trailing silent e
        if ch == "e" and i == n - 1 and has_magic_e and suffix_phones == []:
            i += 1
            continue

        # Single vowels (with magic-e lengthening)
        is_magic_vowel = has_magic_e and suffix_phones == [] and i == n - 3
        if ch == "a":
            phones.append("EY" if is_magic_vowel else "AE")
        elif ch == "e":
            phones.append("IY" if is_magic_vowel else "EH")
        elif ch == "i":
            phones.append("AY" if is_magic_vowel else "IH")
        elif ch == "o":
            phones.append("OW" if is_magic_vowel else "AA")
        elif ch == "u":
            phones.append("UW" if is_magic_vowel else "AH")
        elif ch == "y":
            if i == 0:
                phones.append("Y")
            elif i == stem_end - 1:
                phones.append("IY" if len(w) > 3 else "AY")
            else:
                phones.append("IH")
        # Single consonants
        elif ch == "b":
            phones.append("B")
        elif ch == "c":
            phones.append("S" if nxt in "eiy" else "K")
        elif ch == "d":
            phones.append("D")
        elif ch == "f":
            phones.append("F")
        elif ch == "g":
            phones.append("JH" if nxt in "ei" else "G")
        elif ch == "h":
            phones.append("HH")
        elif ch == "j":
            phones.append("JH")
        elif ch == "k":
            phones.append("K")
        elif ch == "l":
            phones.append("L")
        elif ch == "m":
            phones.append("M")
        elif ch == "n":
            phones.append("N")
        elif ch == "p":
            phones.append("P")
        elif ch == "q":
            phones.append("K")
        elif ch == "r":
            phones.append("R")
        elif ch == "s":
            # Plural/final s after voiced sound tends toward Z
            if i == stem_end - 1 and prv in "aeioubdglmnrvy":
                phones.append("Z")
            else:
                phones.append("S")
        elif ch == "t":
            phones.append("T")
        elif ch == "v":
            phones.append("V")
        elif ch == "w":
            phones.append("W")
        elif ch == "x":
            phones.extend(["K", "S"])
        elif ch == "z":
            phones.append("Z")
        i += 1

    phones.extend(suffix_phones)

    # Assign primary stress to first vowel of stem
    result: List[Tuple[str, int]] = []
    stressed = False
    for p in phones:
        if p in VOWELS and not stressed:
            result.append((p, 1))
            stressed = True
        else:
            result.append((p, 0))
    return result


def word_to_phonemes(word: str) -> List[Tuple[str, int]]:
    """Convert a single word into [(phoneme, stress), ...]."""
    clean = word.lower().strip(".,!?;:\"'")
    if not clean:
        return []
    if clean in LEXICON:
        out: List[Tuple[str, int]] = []
        for tok in LEXICON[clean].split():
            if tok[-1].isdigit():
                out.append((tok[:-1], int(tok[-1])))
            else:
                out.append((tok, 0))
        return out
    return _rule_g2p(clean)


def text_to_phonemes(text: str) -> List[PhonemeToken]:
    """Convert arbitrary English text into a prosodically tagged phoneme sequence."""
    norm = normalize_text(text)
    if not norm:
        return []

    # Split into phrases preserving punctuation type
    chunks = re.findall(r"[^.,!?;:]+[.,!?;:]?", norm)
    tokens: List[PhonemeToken] = [PhonemeToken("SIL", pause_ms=90.0)]

    for chunk in chunks:
        chunk = chunk.strip()
        if not chunk:
            continue
        punc = chunk[-1] if chunk[-1] in ".,!?;:" else "."
        body = chunk[:-1].strip() if chunk[-1] in ".,!?;:" else chunk
        words = [w for w in body.split() if w]
        if not words:
            continue

        phrase_tokens: List[PhonemeToken] = []
        for w_idx, w in enumerate(words):
            wp = word_to_phonemes(w)
            n_p = len(wp)
            for p_idx, (sym, stress) in enumerate(wp):
                word_pos = p_idx / float(max(1, n_p - 1)) if n_p > 1 else 0.5
                phrase_tokens.append(
                    PhonemeToken(
                        symbol=sym if sym in PHONEME_TO_ID else "AH",
                        stress=stress,
                        word_pos=word_pos,
                        phrase_type=punc,
                    )
                )
            if w_idx < len(words) - 1:
                phrase_tokens.append(PhonemeToken("SP", pause_ms=32.0, phrase_type=punc))

        n_ph = len(phrase_tokens)
        for i, tok in enumerate(phrase_tokens):
            tok.phrase_pos = i / float(max(1, n_ph - 1)) if n_ph > 1 else 0.5

        tokens.extend(phrase_tokens)
        pause = 260.0 if punc in ".!?" else 170.0
        tokens.append(PhonemeToken("SIL", pause_ms=pause, phrase_type=punc))

    return tokens


def format_phonemes(tokens: List[PhonemeToken]) -> str:
    """Format phoneme sequence as a compact readable string."""
    parts: List[str] = []
    for t in tokens:
        if t.symbol == "SP":
            parts.append(" ")
        elif t.symbol == "SIL":
            parts.append(" | ")
        else:
            st = str(t.stress) if t.symbol in VOWELS else ""
            parts.append(t.symbol + st)
    return " ".join(p for p in parts if p != " ").replace(" |  | ", " | ").strip(" |")

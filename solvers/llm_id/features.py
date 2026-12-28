"""Text views and stylometric features: how a passage is written, with as little as possible of what it is about.

Ideas shared by many public notebooks of this competition (character shape view, function-word view with the content
masked, typography): nishantdahal "Two-stage LoRA on the public pool", yangkuangou's style-aware n-grams, and
evgendvorkin's forensic EDA. The code here is our own.
"""
import re

import numpy as np

FUNCTION_WORDS = """a about above across after again against all almost along already also although always among an and
another any are around as at away back be became because become been before behind being below between beyond both but by
can cannot could did do does each either else even ever every few for from further had has have he hence her here him his
how however i if in indeed instead into is it its itself just later least less like made make many may me might more most
much must my neither never no nor not nothing now of off often on once one only onto or other others our out over own per
perhaps rather same she should since so some something still such than that the their them themselves then there therefore
these they this those though through throughout thus to together too toward under unless until up upon us very was we were
what when where whether which while who whom whose why will with within without would yet you your""".split()
_FUNCTION_SET = set(FUNCTION_WORDS)
_TOKEN = re.compile(r"\w+|[^\w\s]")
_WORD = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)?")
_SENT = re.compile(r"(?<=[.!?])[\"”’')\]]*\s+")
SUFFIXES = ("ing", "ly", "tion", "ed", "ness", "ity", "ment", "ive", "ous", "al", "s", "ize", "ise")

# Every pattern becomes a rate per 100 words.
PATTERNS = {
    "comma": r",", "semicolon": r";", "colon": r":", "period": r"\.", "question": r"\?", "exclaim": r"!",
    "em_dash_tight": r"\S—\S", "em_dash_spaced": r"\s—\s", "en_dash": r"–", "spaced_hyphen": r"\s-\s",
    "hyphen_word": r"\w-\w", "paren": r"\(", "quote_straight": r"\"", "quote_curly": r"[“”]",
    "apos_straight": r"\w'\w", "apos_curly": r"\w’\w", "single_curly": r"‘", "ellipsis": r"…|\.\.\.",
    "digit": r"\d", "year": r"\b1[5-9]\d\d\b|\b20\d\d\b", "percent": r"%", "math": r"[=^+×≈≤≥∑∫√π]|\\\w|\$",
    "sub_super": r"[⁰¹²³⁴-⁹₀-₉]", "markdown": r"[*_`#]", "newline": r"\n", "slash": r"/",
    "nonascii_letter": r"[À-ɏͰ-Ͽ]", "contraction": r"(?i)\w['’](?:t|s|re|ve|ll|d|m)\b",
    "nt": r"(?i)n['’]t\b", "oxford": r"\w+, \w+(?: \w+)?, (?:and|or) \w", "triad_no_oxford": r"\w+, \w+ and \w",
    "comma_and": r", and\b", "comma_but": r", but\b", "comma_which": r", which\b", "comma_ing": r", \w+ing\b",
    "not_but": r"(?i)\bnot (?:just|only|merely|simply|because|as)\b", "it_is": r"(?i)\bit(?:'s|’s| is)\b",
    "sent_the": r"(?:^|[.!?]\s+)The\b", "sent_this": r"(?:^|[.!?]\s+)Th(?:is|ese)\b", "sent_it": r"(?:^|[.!?]\s+)It\b",
    "sent_but": r"(?:^|[.!?]\s+)(?:But|Yet|And|So)\b", "sent_when": r"(?:^|[.!?]\s+)(?:When|If|As|While|By|In)\b",
    "sent_what": r"(?:^|[.!?]\s+)(?:What|Why|How)\b", "sent_ing": r"(?:^|[.!?]\s+)[A-Z]\w+ing\b",
    "adverb_open": r"(?:^|[.!?]\s+)[A-Z]\w+ly,", "first_person": r"\b(?:I|we|We|our|Our|us|my)\b",
    "second_person": r"(?i)\byou(?:r|rs)?\b", "be_verb": r"(?i)\b(?:is|are|was|were|be|been)\b",
    "passive": r"(?i)\b(?:is|are|was|were|be|been)\s+\w+ed\b", "of_the": r"(?i)\bof the\b", "capital_word": r"\b[A-Z]\w+",
    "colon_sentence": r": [a-z]", "semicolon_however": r"; \w+,", "modal": r"(?i)\b(?:can|could|may|might|must|should|would|will)\b",
}
_COMPILED = {k: re.compile(p) for k, p in PATTERNS.items()}


def shape_view(text):
    """'The Moon's 3 faces' -> 'Xxx Xxxx'x 0 xxxxx': case, word lengths and punctuation without the words."""
    return re.sub(r"[^\W\d_]", lambda m: "X" if m[0].isupper() else "x", re.sub(r"\d", "0", text))


def function_view(text):
    """Function words and punctuation as they are; each other word becomes a suffix class (topic removed)."""
    out = []
    for tok in _TOKEN.findall(text):
        low = tok.lower()
        if not tok[0].isalnum() or low in _FUNCTION_SET:
            out.append(low)
        elif tok[0].isdigit():
            out.append("0")
        else:
            suffix = next((s for s in ("ing", "ly", "tion", "ed", "ity", "ness", "s") if low.endswith(s)), "")
            out.append("W" + suffix)
    return " ".join(out)


def punct_view(text):
    """Only punctuation and sentence rhythm: each run of words is written as its length bucket."""
    out, run = [], 0
    for tok in _TOKEN.findall(text) + ["<end>"]:
        if tok[0].isalnum():
            run += 1
            continue
        if run:
            out.append("n" + str(min(run, 12) if run < 6 else 6 + (min(run, 30) - 6) // 4))
        out.append(tok)
        run = 0
    return " ".join(out)


def ends_view(text, words=12):
    """The opening and the closing words, tagged by position: habits of starting and landing a paragraph."""
    toks = _TOKEN.findall(text)
    return " ".join(["a_" + t for t in toks[:words]] + ["z_" + t for t in toks[-words:]])


VIEWS = {  # name: (text transform, analyzer, n-gram range, lowercase)
    "char": (None, "char", (2, 5), False),
    "word": (None, "word", (1, 2), False),
    "shape": (shape_view, "char", (3, 7), False),
    "function": (function_view, "word", (1, 4), False),
    "punct": (punct_view, "word", (1, 3), False),
    "ends": (ends_view, "word", (1, 2), False),
}


def sentences(text):
    return [s for s in _SENT.split(text.strip()) if s.strip()]


def stylometry_one(text):
    words = _WORD.findall(text)
    n = max(len(words), 1)
    low = [w.lower() for w in words]
    f = {"log_words": np.log(n), "chars_per_word": len(text) / n}
    lens = np.array([len(w) for w in words] or [0], float)
    f.update(word_len=lens.mean(), word_len_sd=lens.std(), long_words=(lens >= 8).mean(), very_long=(lens >= 12).mean(),
             short_words=(lens <= 3).mean())
    sl = np.array([len(_WORD.findall(s)) for s in sentences(text)] or [n], float)
    f.update(n_sent=len(sl), sent_mean=sl.mean(), sent_sd=sl.std(), sent_max=sl.max(), sent_min=sl.min(),
             sent_first=sl[0], sent_last=sl[-1], sent_cv=sl.std() / max(sl.mean(), 1), last_vs_mean=sl[-1] / max(sl.mean(), 1),
             sent_jump=np.abs(np.diff(sl)).mean() if len(sl) > 1 else 0.0, short_sent=(sl <= 8).mean())
    clause = np.array([len(_WORD.findall(c)) for c in re.split(r"[,;:.!?—–()]", text) if c.strip()] or [n], float)
    f.update(clause_mean=clause.mean(), clause_sd=clause.std(), clause_max=clause.max())
    counts = np.unique(low, return_counts=True)[1] if low else np.array([1])
    f.update(ttr=len(counts) / n, hapax=(counts == 1).sum() / n, root_ttr=len(counts) / np.sqrt(n),
             repeat=(counts ** 2).sum() / n ** 2)
    for k, rx in _COMPILED.items():
        f["r_" + k] = 100.0 * len(rx.findall(text)) / n
    for s in SUFFIXES:
        f["x_" + s] = 100.0 * sum(w.endswith(s) and len(w) > len(s) + 2 for w in low) / n
    f["ends_punct"] = float(text.rstrip()[-1:] in ".!?")
    f["function_share"] = sum(w in _FUNCTION_SET for w in low) / n
    bag = dict.fromkeys(FUNCTION_WORDS, 0)
    for w in low:
        if w in bag:
            bag[w] += 1
    f.update({"w_" + w: 100.0 * c / n for w, c in bag.items()})
    return f


def stylometry(texts):
    """(n, d) float32 matrix and its column names."""
    rows = [stylometry_one(t) for t in texts]
    names = list(rows[0])
    return np.array([[r[c] for c in names] for r in rows], np.float32), names

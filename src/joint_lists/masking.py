"""The branding mask: names of politicians, parties and joint lists, slogans, hashtags, links and mentions.

The names and slogans come from data/branding.csv, whose head states the rule by which a term enters. Each is replaced
by the placeholder of its category. Hashtags, links and mentions are masked whole, whatever they say.
"""
import csv
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path

from .paths import REPO

BRANDING_FILE = REPO / "data" / "branding.csv"
KEPT = "kept"  # the category of longer names that contain a term and are left as they are, such as a town's


@dataclass(frozen=True)
class Term:
    text: str  # with ' for a geresh and " for gershayim
    category: str  # politician, party (joint lists included), slogan, or kept
    # Masked only after a word such as "minister" or "party", or, if it is not a politician's name, in quotation marks.
    marked_only: bool = False


def load_branding(file: Path = BRANDING_FILE) -> tuple[Term, ...]:
    """The terms of the branding list. Lines that start with # state its rule and are not terms."""
    with file.open(encoding="utf-8", newline="") as lines:
        rows = csv.DictReader(line for line in lines if not line.startswith("#"))
        return tuple(Term(row["term"], row["category"], row["masked"] == "marked") for row in rows)


# Characters read as one another. Vowel points and direction marks are skipped when looking for a term.
_ALIKE = str.maketrans({**dict.fromkeys("׳’‘`´‛", "'"), **dict.fromkeys("״“”„‟", '"'), **dict.fromkeys("־–—‑‐", "-"), "＃": "#"})
_SKIPPED = re.compile("[\u0591-\u05bd\u05bf\u05c1\u05c2\u05c4\u05c5\u05c7\u200b-\u200f\u202a-\u202e\u2060\u2066-\u2069\ufeff]")
_DIRECTION = "[\u200e\u200f\u202a-\u202e\u2066-\u2069]"  # invisible

_START, _END = r"(?<![^\W_])", r"(?![^\W_])"  # not inside a word; an underscore counts as a space
_GAP = r"[\s_-]*"  # between the words of a name: spaces, a hyphen or nothing
_SLOGAN_GAP = r"[\W_]{1,4}"  # between the words of a slogan: punctuation too
_GERSHAYIM = r"(?:\"|'')"
_QUOTE = r"(?:\"|''?|\*)"  # around a name; an asterisk is Facebook's bold
_BEFORE = r"ו?(?:לכש|כש|מש|ש)?"  # the prefix letters that can come before another prefix
_PREFIX = f"(?:{_BEFORE}[בכלמ]?ה?|[وف]?[بلك]?)"
_ABSORBING = _BEFORE + "[הבכל]"  # these take the place of the article that a name starts with, or it stands before the quotes
_MARKS = {"politician": "השרה|השר|לשר|חה\"כ|ח\"כ", "party": "מפלגת|תנועת|סיעת|רשימת"}
_WHOLE = {
    "link": rf"(?:https?://|www\.)\S+|[\w.+-]+@[\w-]+(?:\.[\w-]+)+"
            rf"|{_START}(?:[a-z0-9-]+\.)+(?:[a-z]{{2,}}/\S*|(?:com|org|net|il){_END})",
    "hashtag": rf"#\w+(?:[\"'-]\w+)*|{_START}[^\W\d]\w*#(?!\w)",  # the mark comes last where it was typed right to left
    "mention": r"(?<![a-z0-9._-])@\w+(?:[.-]\w+)*",  # a Hebrew prefix may touch it
}


def masker(terms: Iterable[Term]) -> Callable[[str], str]:
    """A function that replaces every term, and every hashtag, link and mention, in a text."""
    terms = list(terms)
    category: dict[str, str] = {}
    for term in terms:
        if category.setdefault(_key(term.text), term.category) != term.category:
            raise ValueError(f"{term.text} is in the branding list under two categories")
    anywhere = [term for term in terms if not term.marked_only]
    marked = [term for term in terms if term.marked_only]
    with_article = [term for term in anywhere if term.category in ("party", "slogan") and term.text.startswith("ה")]

    parts = [f"(?P<{name}>{pattern})" for name, pattern in _WHOLE.items()]
    for group, prefix, names in (("name", _PREFIX, _any_of(anywhere)), ("cut", _ABSORBING, _any_of(with_article, start=1))):
        if names:
            parts += [f"{_START}{prefix}-?{_QUOTE}(?P<{group}_quoted>{names}){_QUOTE}{_END}",
                      f"{_START}{prefix}-?{_QUOTE}?(?P<{group}>{names}){_END}"]
    if names := _any_of([term for term in marked if term.category != "politician"]):
        parts.append(f"{_START}{_PREFIX}-?{_QUOTE}(?P<name_marked>{names}){_QUOTE}{_END}")
    for kind, words in _MARKS.items():
        if names := _any_of([term for term in marked if term.category == kind]):
            parts.append(rf"{_START}(?P<mark_{kind}>{_PREFIX}(?:{words})\s+)(?P<name_{kind}>{names}){_END}")
    pattern = re.compile("|".join(parts))

    def replacement(match: re.Match) -> str | None:
        found = {group: text for group, text in match.groupdict().items() if text is not None}
        for whole in _WHOLE:
            if whole in found:
                return f"[{whole}]"
        mark = next((text for group, text in found.items() if group.startswith("mark")), "")
        name = next("ה" * group.startswith("cut") + text for group, text in found.items() if not group.startswith("mark"))
        kind = category[_key(name)]
        return None if kind == KEPT else f"{mark}[{kind}]"

    def mask(text: str) -> str:
        places = [at for at, letter in enumerate(text) if not _SKIPPED.match(letter)]
        plain = "".join(low if len(low := text[at].lower()) == 1 else text[at] for at in places).translate(_ALIKE)
        done, last = [], 0
        for match in pattern.finditer(plain):
            new = replacement(match)
            if new is not None:
                done += [text[last:places[match.start()]], new]
                last = places[match.end() - 1] + 1
        return "".join([*done, text[last:]])

    return mask


def without_hashtag_markers(text: str) -> str:
    """A masked text with nothing left where a hashtag stood: neither the placeholder nor the direction marks that touch it."""
    return " ".join(re.sub(rf"{_DIRECTION}*\[hashtag\]{_DIRECTION}*", " ", text).split())


def _key(name: str) -> str:
    """The letters of a name alone, by which a match is found again in the list."""
    return re.sub(r"[\W_]", "", name.lower())


def _any_of(terms: list[Term], start: int = 0) -> str:
    """One pattern for all the terms, each from letter `start` on: grouped by first letter, which is faster, longest first."""
    forms = {(term.text[start:].lower(), term.category == "slogan") for term in terms}
    ordered = sorted(forms, key=lambda form: (form[0][0], -len(form[0]), form[0]))
    return "|".join(f"{first}(?:{'|'.join(_pattern(*form)[1:] for form in group)})"
                    for first, group in groupby(ordered, key=lambda form: form[0][0]))


def _pattern(text: str, slogan: bool) -> str:
    """The spellings of one term. It starts with a letter or digit."""
    words = re.findall(r"[^\W_][\w\"']*", text)
    letters = {"'": "'?", '"': _GERSHAYIM}
    return (_SLOGAN_GAP if slogan else _GAP).join("".join(letters.get(letter, letter) for letter in word) for word in words)

"""The times a text tells the person it is for: how long, how soon, at what hour. Agents guess them badly, so none reaches him
unasked (owner 2026-12-23: « Stop talking about time also, you don't have a great notion of it »): a card holding one is refused
(`OwnerQuestion.unclear`), a rewritten message leaves it out. A fact of his own is none of these: his meeting, a shop's opening
hours, a billed hour or an expiry, named in the same sentence; a date; a frequency; words quoted, in code or in a link."""

import re
from collections.abc import Iterator

_NUMBER = r"(?:\d+(?:[.,]\d+)?|an?|one|two|three|a few|a couple of|half an|une?|deux|trois|quelques)"
_COUNT = rf"{_NUMBER}(?:\s?(?:[-–]|to|or|à|ou)\s?{_NUMBER})?"
_SPAN = r"(?:min(?:ute)?s?|h(?:ou)?rs?|heures?|demi-heures?|quarts? d['’]heure)"
#: An estimate or an hour, English and French.
_TIME = re.compile(
    r"\bETAs?\b"
    r"|(?<![\w:./-])(?:[01]?\d|2[0-3])(?::[0-5]\d(?!:?\d)|\s?h(?:\s?[0-5]\d)?\b(?!/))(?:\s?[ap]m\b)?|\b(?:1[0-2]|[1-9])\s?[ap]m\b"
    rf"|\b{_COUNT}\s?(?:more\s|autres\s)?{_SPAN}\b|\b\d+\s?h\b(?!/)"
    rf"|\b(?:in|within|under|dans|d['’]ici|sous)\s(?:about\s|around\s|environ\s|~\s?)?{_COUNT}\s(?:days?|weeks?|months?|jours?|semaines?|mois)\b"
    r"|\bwithin the (?:hour|day|week)\b|\bdans (?:l['’]heure|la (?:minute|journée|soirée|semaine))\b"
    r"|\b(?:by|before|d['’]ici|avant)\s(?:tonight|tomorrow|noon|midnight|the end of the (?:day|week)|this (?:afternoon|evening)|ce soir|demain|midi|minuit"
    r"|la fin de la (?:journée|semaine))\b"
    r"|\b(?:ready|live|fixed|done|finished|prête?s?|en ligne|corrigée?s?|réparée?s?|finie?s?|terminée?s?)\s"
    r"(?:tomorrow|tonight|next week|demain|ce soir|la semaine prochaine)\b"
    r"|(?<!as )\bsoon\b(?! as)|\bshortly\b|\bbientôt\b|\bsous peu\b|\bd['’]ici peu\b|\bprochainement\b", re.IGNORECASE)
#: What is read as no time at all: quoted words, code, a link, a frequency (« every 10 minutes »), a rate (« 60 € an hour »).
_ASIDE = re.compile(
    r"«[^»]*»|“[^”]*”|\"[^\"\n]*\"|`[^`\n]*`|https?://[^\s<>)]+"
    rf"|(?:\b(?:every|once|twice|times|toutes les)|[€$£]\s?\d+(?:[.,]\d+)?|\d\s?(?:[€$£]|euros?|dollars?))\s{_COUNT}\s?{_SPAN}\b", re.IGNORECASE)
#: What an hour belongs to: his meetings, a place's opening hours.
_AGENDA = r"meetings?|appointments?|calendar|call with|opening hours|réunions?|rendez-vous|rdv|agenda|visios?|appel avec|horaires?"
#: What makes the times of its sentence a fact of his own.
_HIS = re.compile(rf"\b(?:{_AGENDA}|open (?:from|until|till)|(?:opens|closes) at|closed|ouvert\w*|ouvre à|ferme à|fermée?s?"
                  r"|expir\w*|invoic\w*|billed|factur\w*)\b", re.IGNORECASE)
_SENTENCE_END = re.compile(r"(?<!\bM)(?<!\bMr)(?<!\bDr)(?<!\bMrs)[.;!?](?=\s|$)|\n")
_ASKED = re.compile(
    rf"\b(?:{_AGENDA})\b|\bhow (?:long|soon|much time)\b|\bwhat time\b|\bwhen\s(?:will|is|are|was|were|did|does|do|can|should)\b|\bcombien de temps\b"
    r"|\bquand\s(?:est|sera|seront|sont|a|ont|vas?)\b|\bc['’]est (?:pour )?quand\b|\bquelle heure\b", re.IGNORECASE)


def _told(text: str, about: str = "") -> Iterator[re.Match[str]]:
    """Each time `text` tells, at its place in it."""
    if _HIS.search(about):
        return
    read = _ASIDE.sub(lambda aside: " " * len(aside.group()), text)
    start = 0
    for end in [*(found.end() for found in _SENTENCE_END.finditer(read)), len(read)]:
        if _HIS.search(read, start, end) is None:
            yield from _TIME.finditer(read, start, end)
        start = end


def times_told(text: str, about: str = "") -> tuple[str, ...]:
    """The words of `text` that tell a time, each once; none when what it is `about` is a fact of his own (a meeting he moves)."""
    return tuple(dict.fromkeys(found.group().strip() for found in _told(text, about)))


def without_times(text: str) -> str:
    """`text` with every time it tells taken out."""
    kept, start = [], 0
    for found in _told(text):
        kept.append(text[start:found.start()])
        start = found.end()
    return " ".join([*kept, text[start:]])


def asks_time(text: str) -> bool:
    """Whether his words ask for a time, or for what holds one (his agenda, opening hours): an answer to them may tell it."""
    return any(pattern.search(text) is not None for pattern in (_ASKED, _TIME))

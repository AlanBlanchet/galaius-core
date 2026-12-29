"""The times a text tells the person it is for: how long, how soon, which day, at what hour. Agents guess them badly, so none
reaches him unasked (owner 2026-12-23: « Stop talking about time also, you don't have a great notion of it »): a card holding one
is refused (`OwnerQuestion.unclear`), a rewritten message leaves it out. A time of a fact of his own is none of these: the hour
of his meeting, a shop's opening hours, an expiry, billed hours; the estimate beside it in the same sentence still is. Nor is a
date that is no deadline (« on the 28th », never « by the 28th »), a frequency, a rate, a thing as it stands now (« today's draft »),
or words quoted, in code or in a link."""

import re
from bisect import bisect_left, bisect_right
from collections.abc import Iterator

_NUMBER = r"(?:\d+(?:[.,]\d+)?|an?|one|two|three|a few|a couple of|half an|une?|deux|trois|quelques)"
_COUNT = rf"{_NUMBER}(?:\s?(?:[-–]|to|or|à|ou)\s?{_NUMBER})?"
_SPAN = r"(?:min(?:ute)?s?|h(?:ou)?rs?|heures?|demi-heures?|quarts? d['’]heure)"
_DAY = (r"\b(?:today|(?:the day after )?tomorrow|tonight|this (?:afternoon|evening|week|weekend)|next (?:week|month)"
        r"|aujourd['’]hui|(?:après-)?demain|ce (?:soir|week-end)|cet après-midi|cette (?:nuit|semaine)|la semaine prochaine|le mois prochain)\b")
_MONTH = (r"(?:january|february|march|april|may(?=\s\d)|june|july|august|september|october|november|december"
          r"|janvier|février|mars|avril|mai|juin|juillet|août|septembre|octobre|novembre|décembre)")
_WEEKDAY = r"(?:(?:mon|tues|wednes|thurs|fri|satur|sun)day|lundi|mardi|mercredi|jeudi|vendredi|samedi|dimanche)"
#: A rank that names a day, never a thing (« before the 28th », not « before the 2nd screen »).
_RANK = r"(?=\s*(?:[.,;:!?)»]|$|(?:of|at|and|but|so|or|if|for|to|in|au|et|mais|ou|si|pour)\b))"
_DATE = (rf"(?:(?:next\s|this\s|le\s)?{_WEEKDAY}(?:\s(?:prochain|\d{{1,2}}\s{_MONTH}))?|{_MONTH}(?:\s\d{{1,2}}(?:st|nd|rd|th)?\b)?|(?:the\s)?\d{{1,2}}(?:st|nd|rd|th)(?:\s(?:of\s)?{_MONTH}|{_RANK})"
         rf"|(?:the\s|le\s)?\d{{1,2}}(?:er)?\s{_MONTH}|le\s(?:\d{{1,2}}\b(?!\s?[%€])|1er{_RANK})|\d{{4}}-\d\d-\d\d|\d{{1,2}}/\d{{1,2}}(?:/\d{{2,4}})?"
         r"|the end of (?:the\s)?month|la fin du mois|fin du mois)(?:,?\s20\d\d)?")
#: A day a work is promised for.
_DEADLINE = (rf"\b(?:by|before|no later than|d['’]ici(?:\sà|\sau)?|avant|au plus tard|(?:due|ready|planned|prête?s?|prévue?s?)(?:\son|\sfor|\spour)?)\s{_DATE}(?!\w)")
_ESTIMATE = (
    rf"{_DEADLINE}|"
    r"\bETAs?\b"
    r"|(?<![\w:./-])(?:[01]?\d|2[0-3])(?::[0-5]\d(?!:?\d)|\s?h(?:\s?[0-5]\d)?\b(?!/))(?:\s?[ap]m\b)?|\b(?:1[0-2]|[1-9])\s?[ap]m\b"
    rf"|\b{_COUNT}\s?(?:more\s|autres\s)?{_SPAN}\b|\b\d+\s?h\b(?!/)"
    rf"|\b(?:in|within|under|dans|d['’]ici|sous)\s(?:about\s|around\s|environ\s|~\s?)?{_COUNT}\s(?:days?|weeks?|months?|jours?|semaines?|mois)\b"
    r"|\bwithin the (?:hour|day|week)\b|\bdans (?:l['’]heure|la (?:minute|journée|soirée|semaine))\b"
    r"|\b(?:by|before|d['’]ici|avant)\s(?:tonight|tomorrow|noon|midnight|the end of the (?:day|week)|this (?:afternoon|evening)|ce soir|demain|midi|minuit"
    r"|la fin de la (?:journée|semaine))\b"
    r"|(?<!as )\bsoon\b(?! as)|\bshortly\b|\bbientôt\b|\bsous peu\b|\bd['’]ici peu\b|\bprochainement\b")
#: An estimate, a deadline, a day said from today or an hour, English and French.
_TIME = re.compile(f"{_ESTIMATE}|{_DAY}", re.IGNORECASE)
#: What is read as no time at all: quoted words, code, a link, a frequency (« every 10 minutes »), a rate (« 60 € an hour »), what a
#: day cost (« 12 € today »), a thing as it stands now.
_MONEY = r"(?:[€$£]\s?\d+(?:[.,]\d+)?|\d\s?(?:[€$£]|euros?|dollars?))"
#: A thing as it stands now, never a day told (« 46 % in today's draft », « la version d'aujourd'hui »). The same words tell a day
#: when the thing only names a work on it (« today's page fix »), runs late (« today's report is late ») or hides an hour (« today's 18h version »).
_THING = (r"(?:apps?|applis?|applications?|drafts?|versions?|designs?|layouts?|mockups?|screens?|pages?|menus?|sites?|software|products?|documents?|reports?|videos?"
          r"|brouillons?|maquettes?|écrans?|logiciels?|dispositions?|rapports?|vidéos?)")
_ACT = r"(?:fix|update|build|release|repair|delivery|review|launch|deploy|rollout)"
_LATE = r"(?:is|are|was|were|runs?|est|sont|était|étaient)\s(?:late|overdue|delayed|behind|en retard|retardée?s?)\b"
_PRESENT = (rf"\btoday['’]s\s(?:[^\W\d]+\s)?{_THING}\b(?:(?<=s)|(?!(?:['’]s)?\s{_ACT}\b))(?!\s{_LATE})"
            rf"|\b{_THING}\sd['’]aujourd['’]hui\b(?!\s{_LATE})")
_ASIDE = re.compile(r"«[^»]*»|“[^”]*”|\"[^\"\n]*\"|`[^`\n]*`|https?://[^\s<>)]+"
                    rf"|(?:\b(?:every|once|twice|times|toutes les)|{_MONEY})\s{_COUNT}\s?{_SPAN}\b|{_MONEY}\s{_DAY}|{_PRESENT}", re.IGNORECASE)
#: A fact of his own that has a time: his meeting, a place's opening hours, an expiry, a bill.
_FACT = (r"\b(?:meetings?|appointments?|calendar|call with|opening hours|réunions?|rendez-vous|rdv|agenda|visios?|appel avec|horaires?"
         r"|expir\w*|renew\w*|renouvel\w*|invoic\w*|billed|factur\w*"
         r"|(?P<opening>open (?:from|until|till)|(?:opens|closes) at|closed|ouvert\w*|ouvre à|ferme à|fermée?s?))\b")
_HIS = re.compile(_FACT, re.IGNORECASE)
#: Where his facts are written, never one by itself: « the calendar opens in 2 hours » is a work.
_LISTING = re.compile(r"calendar|agenda", re.IGNORECASE)
#: Work told as moving or finished: a time in its clause is that work's, never his fact's.
_WORKING = re.compile(
    r"\b(?:live|ready|done|fixed|finish\w*|lands?|landing|ships?|shipped|comes?|coming|arriv\w*|reach\w*|works?|working|takes?|taking|needs?|waits?|back|online"
    r"|prête?s?|en ligne|corrigée?s?|réparée?s?|fini\w*|termin\w*|livrée?s?|vien\w*|march(?:e|ent|era|eront)|fonctionne\w*|opens? in|ouvr\w* dans|prend\w*|prenn\w*|faut|faudra|attend\w*)\b", re.IGNORECASE)
#: The work itself or what is worked on, named before his fact or right after it (« the fix of the meeting panel », « the meeting fix »):
#: it is the subject there, his fact is not.
_WORK = re.compile(
    r"\b(?:fix(?:es)?|updates?|builds?|releases?|repairs?|versions?|features?|deliver(?:y|ies)|panels?|pages?|tabs?|views?|screens?|buttons?|popups?|menus?"
    r"|corrections?|correctifs?|mises? à jour|réparations?|fonctions?|fonctionnalités?|livraisons?|panneaux?|onglets?|vues?|écrans?|boutons?)\b", re.IGNORECASE)
#: The only words that may stand between his fact and its time, or beside a time that goes on from the clause before. A place word
#: ties the two whatever the clause is about (« ready for your meeting at 14:00 »); a verb only when his fact is its subject.
_PLACE_WORD = r"(?:at|on|from|until|till|to|the|of|à|de|du|des|le|la|au|jusqu['’]à|jusqu['’]au|d['’])"
_LINK_WORD = (rf"(?:{_PLACE_WORD}|is|are|starts?|begins?|opens?|ends?|lasts?|set|planned|moved|and|then|for|in"
              r"|est|sont|a lieu|commence|ouvre|finit|dure|prévue?s?|déplacée?s?|et|puis|dans|pour)")
_PLACED = re.compile(rf"(?:\s|{_PLACE_WORD}(?!\w))*", re.IGNORECASE)
_LINKS = re.compile(rf"(?:\s|{_LINK_WORD}(?!\w))*", re.IGNORECASE)
_BEFORE_FACT = re.compile(rf"(?:['’]s)?\s{_FACT}", re.IGNORECASE)
_SENTENCE_END = re.compile(r"(?<!\bM)(?<!\bMr)(?<!\bDr)(?<!\bMrs)[.;!?](?=\s|$)|\n")
_CLAUSE_END = re.compile(r"[,:](?=\s)|[()]|\s[-–—]\s|\b(?:and|but|so|while|whereas|then|before|after|once|because"
                         r"|et|mais|donc|puis|alors|pendant|tandis|avant|après(?!-)|car)\b", re.IGNORECASE)
_ASKED = re.compile(
    r"\bhow (?:long|soon|much time)\b|\bwhat time\b|\bwhen\s(?:will|is|are|was|were|did|does|do|can|should)\b|\bcombien de temps\b"
    r"|\bquand\s(?:est|sera|seront|sont|a|ont|vas?)\b|\bc['’]est (?:pour )?quand\b|\bquelle heure\b|" + _ESTIMATE, re.IGNORECASE)


def _his_own(clause: str) -> bool:
    """Whether the times of `clause` are a fact of his own's: it names one, and no work told as moving or finished."""
    fact = _HIS.search(clause)
    return (fact is not None and _WORKING.search(clause) is None and _WORK.search(clause, 0, fact.start()) is None
            and _WORK.match(clause, fact.end() + 1) is None)


def _told_in(sentence: str, about_his: bool) -> Iterator[re.Match[str]]:
    """Each time one `sentence` tells, a fact of his own's aside: the time of a clause naming one, the one right beside it whatever
    else the clause says, and the next clause's when the fact still waits for its time (« your meeting with Ada and Léo is at 14:00 »)."""
    times = list(_TIME.finditer(sentence))
    begun = [time.start() for time in times]
    outside = _TIME.sub(lambda time: "0" * len(time.group()), sentence)  # « before tomorrow », « 1 or 2 hours »: no clause ends inside a time
    cuts = [0, *(cut.start() for cut in _CLAUSE_END.finditer(outside)), len(sentence)]
    clauses = [(start, sentence[start:end], times[bisect_left(begun, start):bisect_left(begun, end)]) for start, end in zip(cuts, cuts[1:])]
    facts, subjects, linked = [], [], 0  # where a time tied to his fact may start from, whether that fact is its clause's subject, where its last time ended
    waiting, before = about_his, about_his or (len(clauses) > 1 and _his_own(clauses[1][1]))
    for start, clause, inside in clauses:
        work = _WORK.search(clause)
        for fact in _HIS.finditer(clause):
            subject = work is None or fact.start() < work.start()
            if _LISTING.fullmatch(fact.group()) is None and (subject or fact["opening"] is None):
                facts.append(start + fact.end())
                subjects.append(subject)
        named = _his_own(clause)
        bare = bool(inside) and re.fullmatch(rf"(?:[\s,:()–—-]|{_LINK_WORD}(?!\w))*", _TIME.sub(" ", clause), re.IGNORECASE) is not None
        his = named or (before if bare else waiting and _WORKING.search(clause) is None and work is None)
        for time in inside:
            earlier = bisect_right(facts, time.start())
            fact = facts[earlier - 1] if earlier else 0
            near, links = (linked, _LINKS) if linked >= fact else (fact, _LINKS if subjects[earlier - 1] else _PLACED)
            if near and links.match(sentence, near).end() >= time.start() or _BEFORE_FACT.match(sentence, time.end()):
                linked, named = time.end(), True
            elif not his:
                yield time
        waiting = about_his or (not inside and (named or waiting))
        before = his or named if inside or named else before


def _told(text: str, about: str) -> Iterator[tuple[int, int]]:
    """Where each time `text` tells starts and ends."""
    read = _ASIDE.sub(lambda aside: " " * len(aside.group()), text)
    start = 0
    for end in [*(found.end() for found in _SENTENCE_END.finditer(read)), len(read)]:
        yield from ((start + time.start(), start + time.end()) for time in _told_in(read[start:end], _his_own(about)))
        start = end


def times_told(text: str, about: str = "") -> tuple[str, ...]:
    """The words of `text` that tell a time, each once. `about`: what it answers; when that is a fact of his own (a meeting he
    moves), its hours are too, never the time of a work beside it."""
    return tuple(dict.fromkeys(text[start:end].strip() for start, end in _told(text, about)))


def without_times(text: str, about: str = "") -> str:
    """`text` with every time it tells (`times_told`) taken out."""
    kept, last = [], 0
    for start, end in _told(text, about):
        kept.append(text[last:start])
        last = end
    return " ".join([*kept, text[last:]])


def asks_time(text: str) -> bool:
    """Whether his words ask how long, how soon or when, or name an hour or a delay: an answer to them may tell one. A day he only
    mentions (« I saw it today ») asks for none."""
    return _ASKED.search(text) is not None

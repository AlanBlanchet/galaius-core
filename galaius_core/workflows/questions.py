"""A question an agent puts to the owner WITHOUT waiting on it: posted as a card in his conversation with one-tap answers,
his pick handed back later as his own message, like one he types while it works (owner 2026-11-02: « A user expects work
to be done automatically. So only ask for critical things »; 15:24: asking never blocks the asker, and only the
coordinator — his entry point — asks him).

Only a conversation's coordinator asks (a run no other run launched), only for a reason in `Criticality`; every other
fork its agent decides, says in one line, and keeps working. A question stays open on its run until a message from the
person carries its `answer_id`: his answer is sent under that id, so a retried tap is the same message and the card
closes on the one that landed.

Every card ends with his own words (« Autre », owner 2026-11-07: « I'd like a final choice, which is what I want … I could
just manually type or speak »): no question refuses them. A question names what it is about and what each answer costs him
(owner 2026-11-12: « You must make your questions more concret if you want something from me »)."""

import re
from collections.abc import Iterable
from typing import Annotated, Literal, Self, get_args
from secrets import token_hex
from time import time
from unicodedata import combining, normalize
from uuid import UUID, uuid5

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, computed_field, model_validator

from galaius_core.wire import WireRequest
from galaius_core.workflows.contracts import FILE_KEY
from galaius_core.workflows.times import times_told

#: The only reasons a coordinator may put a question to the owner: an act that cannot be taken back, touches production,
#: publishes to an audience he does not control, needs a credential he holds, opens a new access, or spends past his cap.
Criticality = Literal["destructive", "prod", "public", "credential", "new_access", "spend_past_cap"]
CRITICALITIES: tuple[Criticality, ...] = get_args(Criticality)
#: A news item for him, no question (owner 2026-12-09: « Anything useful that I should be aware of, anything concerning, any ideas
#: … only the important things … I would reply whenever I want »): it travels as a card with no options, his own words its only
#: answer, rung, pushed and sent to his chats like a question.
NEWS = "news"
#: What his card asks of him, said by its agent and never guessed (owner 2026-12-30: « peut-être qu'il attend pas uniquement une réponse
#: où il a […] il veut juste me montrer »): `shown`: only to look at (a news); `one`: he picks one answer; `several`: he keeps those he wants;
#: `approve`: one thing he accepts or has changed.
QuestionKind = Literal["shown", "one", "several", "approve"]
#: The two answers of an `approve`, in order, and what the second does: said in the card's language, never by its agent.
APPROVE_WORDS: dict[str, tuple[str, str, str]] = {"fr": ("Ça me va", "À changer", "tu dis ce qui doit changer"), "en": ("Looks good", "Change it", "you say what to change")}
#: « None of these pictures », as the asking agent reads it.
_NONE_FITS = {"fr": "aucune ne va", "en": "none of them fits"}
#: Questions one run may leave open at once: a fourth is refused until he answers one.
OPEN_MAX = 3
#: Characters of a news told at length, at most: one page he reads in a sitting.
EXPLANATION_MAX = 4000
#: Files one news may come with.
NEWS_FILES_MAX = 20
#: How an option is named on its button and in his answer, in order.
QUESTION_LETTERS = "ABCDEFGH"
#: Answers told in words, at most; past it, only answers he tells apart by their pictures (`OwnerQuestion.more_options`).
WORDED_MAX = 4
#: An internal id (a run, commit or question id): it names nothing he knows, so no new question carries one. A hex word of 8+
#: mixing digits and letters (never a colour after « # », nor an amount and its unit like « 15000fcfa »), or any id-shaped
#: word after the noun naming it (« commit 9530592 »).
INTERNAL_ID = re.compile(r"(?<![#\w])(?=[0-9a-f]*[0-9])(?=[0-9a-f]*[a-f])(?![0-9]+[a-f]+\b)[0-9a-f]{8,}\b"
                          r"|\b(?:run|commit|sha|question|card|carte)\s+[0-9a-f]{6,}\b", re.IGNORECASE)
#: How agents name each other, never words he chose: a role slug (« backend-engineer »), « community agent », « sub-agent »,
#: « agent's », « coordinator ».
AGENT_TALK = re.compile(r"\b[a-z]+-(?:engineer|critic|tester|analy[sz]er|manager|strategist|researcher|scientist|modeler|auditor|"
                         r"optimizer|synthesizer|reviewer)\b|\bcommunity agents?\b|\bsub-?agents?\b|\bsous-agents?\b|\bagent's\b|"
                         r"\bcoordinat(?:or|eur)\b", re.IGNORECASE)
LINK = re.compile(r"https?://[^\s»)]+")
#: A cost that says there is none, in the words agents write it.
_NO_COST = re.compile(r"\s*(?:rien|aucune?|nothing|none|no cost|free|gratuit|sans frais|n/?a|0)\b(?:\s+(?:cost|coût|frais))?[\s.,€$]*$", re.IGNORECASE)
#: Words of one question, at most: past it he reads it twice.
QUESTION_WORDS = 30
#: Characters of what one answer does, at most: it stands under its label, in one short line.
EFFECT_MAX = 100
#: An act that only tries our own work (a test written in his space, a guard, a copy checked): never his to answer. Owner
#: 2026-12-21: « You do understand that these quetions just make no sens for a user ? » (« Je fais un test d'écriture dans ton
#: Drive pro … ? », « Test seul »). The word « test » alone is no fault: another product's own test mode is his to know.
_TRY = r"(?:essa(?:i|ie|ies|yer|yé|yée|yons)|test(?:e|er|é|ée|ons|ed|ing|s)?|try|trial)"
_OURS = re.compile(rf"\b{_TRY}\s+(?:d['’]\s*(?:écriture|suppression|envoi|accès)|de\s+(?:suppression|lecture|renommage)|réel|simulés?|seul(?:ement)?|only|"
                   rf"(?:(?:le|la|les|l['’]|du|de\s+la|mon|ma|notre|the|our|my|new|of)\s*)*(?:nouve(?:au|lle)\s+|new\s+)?(?:garde(?:-fou)?s?|guards?|correctif|script|fix)\b)"
                   r"|\b(?:write|writing|delete|deletion|send|sending|dry)[\s-]+(?:test|trial|run)\b"
                   r"|\b(?:dossier|fichier|document|folder|file)s?\s+(?:d['’]\s*essai|(?:de\s+)?test)\b|\b(?:test|trial)\s+(?:folder|file|document|write)s?\b"
                   r"|\b(?:garde(?:-fou)?|guard)\b[^.?!]{0,40}\b(?:vérifiée?|essayée?|testée?|checked|verified|tested|tried)\b", re.IGNORECASE)
#: The words that tell French from English, whatever the sentence is about.
_FRENCH = frozenset("le la les un une des du de et ou est sont que qui dans sur pour avec pas ne je tu il elle on nous vous ton ta tes mon ma votre vos ce cette ces "
                    "au aux par plus sans si oui non mais rien être fait lequel laquelle quel quelle c'est l'app d'un d'une".split())
_ENGLISH = frozenset("the a an and or is are of to in on for with not no do does your you i we they it this that these which what how may can should will from by "
                     "my our be as at if yes but nothing stays keep".split())
#: Words that say nothing of what a question is about (`OwnerQuestion.same_thing`).
_EMPTY = _FRENCH | _ENGLISH | frozenset("oui non aucun aucune faire fais peux peut veux veut comment quoi donc ainsi seul seulement ensuite only then both want need about".split())
#: The share of the shorter question's words the other must hold for the two to be one question (`OwnerQuestion.same_thing`).
SAME_SHARE = 0.5
#: Every answer id is derived in this namespace from its question's id (`OwnerQuestion.answer_id`).
_ANSWERS = UUID("6f1c2a52-3b0e-4f43-9b39-6a9f1f7d2c11")


def spoken(text: str) -> Literal["fr", "en"] | None:
    """The language `text` is written in, French or English; None when its words do not tell (a name, a number, « OK »)."""
    words = re.findall(r"[a-zà-ÿ]+(?:['’][a-zà-ÿ]+)?", LINK.sub(" ", re.sub(r"«[^»]*»|“[^”]*”", " ", text)).casefold())
    french = sum(word.replace("’", "'") in _FRENCH or re.match(r"(?:l|d|j|qu|n|s|c|m|t)['’]", word) is not None for word in words) + len(re.findall(r"[éèêàùçœîôû]", " ".join(words)))
    english = sum(word in _ENGLISH for word in words)
    return None if french == english else "fr" if french > english else "en"


def about_our_tests(text: str) -> str | None:
    """The words of `text` that speak of trying our own work (`_OURS`), None when it does not."""
    found = _OURS.search(text)
    return found.group().strip() if found else None


def _line(longest: int) -> type[str]:
    """One line of at most `longest` characters, stripped, never empty."""
    return Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=longest, pattern=r"^[^\r\n]*$")]  # type: ignore[return-value]


class QuestionOption(BaseModel):
    """One answer he can tap: what it is, what happens for him when he picks it, and what that costs him."""

    #: Read back with its question from a PC's record (`OwnerQuestion`): a field a newer galaius adds is ignored, never the loss of
    #: the whole card.
    model_config = ConfigDict(frozen=True, extra="ignore")

    label: _line(60)
    consequence: _line(160)
    #: What picking it costs him: money, or what he has to do (« 0,15 $ », « tu te reconnectes », « rien »); None only on a
    #: question an older galaius asked (`OwnerQuestion.unclear` requires it of every new one).
    cost: _line(80) | None = None
    #: The picture that stands for it, one of its question's `files` by its key: he presses the picture.
    picture: str | None = Field(default=None, pattern=FILE_KEY, exclude_if=lambda value: value is None)

    @property
    def shown(self) -> Self:
        """It as his card shows it: a cost that says there is none (« rien ») is no line (owner 2026-12-21, « Costs you : rien »)."""
        return self if self.cost is None or _NO_COST.match(self.cost) is None else self.model_copy(update={"cost": None})


class QuestionAnswer(WireRequest):
    """What he answered: one option by its index, the several he keeps, or none of them; his own words beside any of these, or alone
    (« Autre », on every card)."""

    option: int | None = Field(default=None, ge=0, lt=len(QUESTION_LETTERS))
    #: Those he keeps, of a `several` question.
    options: tuple[Annotated[int, Field(ge=0, lt=len(QUESTION_LETTERS))], ...] = Field(default=(), max_length=len(QUESTION_LETTERS))
    #: None of the pictures he was shown.
    none: bool = False
    #: His own words, as typed or spoken: line breaks kept (the card's box takes Shift+Enter), whole at any length (owner
    #: « Aucune limite de caractères sur ce que j'écris »).
    text: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)] | None = None

    @model_validator(mode="after")
    def _one(self) -> Self:
        picks = (self.option is not None) + bool(self.options) + self.none
        if picks > 1 or (not picks and self.text is None):
            raise ValueError("an answer is one option, the several he keeps, none of them, or his own words")
        if len(set(self.options)) != len(self.options):
            raise ValueError("each option he keeps is named once")
        return self


#: Why a question is refused when it is not his to answer, and what its agent does instead.
NOT_HIS = ("not his to answer: our own tests, guards, copies, checks and tools are yours. Check on a copy, never in his files or accounts, decide, "
           "and say the result in one line; ask only for what he gains or loses")


#: The endings of the files a card draws as a picture.
_PICTURES = frozenset(("png", "jpg", "jpeg", "gif", "webp", "avif", "svg"))


class NewsFile(BaseModel):
    """A file a news comes with, kept under `key` for the run that tells it: what his page lists and opens."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    key: str = Field(pattern=FILE_KEY)
    name: str = Field(min_length=1, max_length=200)
    size: int | None = Field(default=None, ge=0)

    @property
    def is_picture(self) -> bool:
        """Whether his card draws it as a picture."""
        return self.key.rpartition(".")[2] in _PICTURES


class OwnerQuestion(BaseModel):
    """A critical question of one run, as its card shows it and its record keeps it. A record an older galaius wrote reads too
    (no `subject` nor costs, an `allow_custom` key it ignores): its card still shows and takes his answer. What a NEW
    question must say is `unclear`'s."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    id: str = Field(default_factory=lambda: token_hex(16), pattern=r"^[0-9a-f]{32}$")
    at: float = Field(default_factory=time)
    #: What it is about, named as he knows it: the file, screen, server, account or amount it acts on (None: asked by an older
    #: galaius).
    subject: _line(120) | None = None
    question: _line(200)
    #: 2 to 4; none on a news item.
    options: tuple[QuestionOption, ...] = Field(default=(), max_length=WORDED_MAX)
    #: Its answers past the fourth, each a picture like the first four. Apart, as `his_taste` is: a galaius of an earlier version reads a
    #: record holding them all the same.
    more_options: tuple[QuestionOption, ...] = Field(default=(), max_length=len(QUESTION_LETTERS) - WORDED_MAX, exclude_if=lambda value: not value)
    #: It asks what he likes (a look, a name, a picture), which nobody else can say; its `criticality` is « public ».
    his_taste: bool = Field(default=False, exclude_if=lambda value: not value)
    #: The option the agent would take, by index: marked on the card.
    recommended: int = Field(default=0, ge=0)
    criticality: Criticality | Literal["news"]
    #: What it asks of him; None: asked by an older galaius, which did not say.
    kind: QuestionKind | None = Field(default=None, exclude_if=lambda value: value is None)
    #: A news item's link to open (https), if any.
    link: Annotated[str, StringConstraints(strip_whitespace=True, max_length=500, pattern=r"^https://\S+$")] | None = None
    #: A news item told at length, line breaks kept: what it is about, what it changes for him, what he has to do. Read on its page; his
    #: devices ring with `question` alone.
    explanation: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=EXPLANATION_MAX)] | None = Field(default=None, exclude_if=lambda value: value is None)
    #: What a news item comes with, in its agent's order.
    files: tuple[NewsFile, ...] = Field(default=(), exclude_if=lambda value: not value)
    #: Why this one cannot be decided without him, in one line.
    reason: _line(160)

    @model_validator(mode="after")
    def _recommends_one(self) -> Self:
        if self.news:
            if self.options:
                raise ValueError("a news item has no options: his own words answer it")
            return self
        if len(self.options) < 2:
            raise ValueError("a question has 2 to 4 options")
        if self.recommended >= len(self.options):
            raise ValueError(f"recommended names one of the {len(self.options)} options (0-based)")
        if len({option.label.casefold() for option in self.answers}) != len(self.answers):
            raise ValueError("each option has its own label")
        pictures = [option.picture for option in self.answers if option.picture is not None]
        if self.more_options and (len(self.options) < WORDED_MAX or len(pictures) < len(self.answers)):
            raise ValueError(f"past {WORDED_MAX} options, each has its picture")
        if len(set(pictures)) != len(pictures) or not set(pictures) <= {file.key for file in self.files}:
            raise ValueError("each option's picture is its own, one of the question's files")
        return self

    @property
    def answers(self) -> tuple[QuestionOption, ...]:
        """Every answer he can press, in order."""
        return self.options + self.more_options

    def unclear(self) -> tuple[str, ...]:
        """Why he could not answer this question cold, from his phone, without the asker's context — what a NEW question is
        refused for (galaius `ask_owner`); empty when it is clear."""
        problems = []
        if self.subject is None or len(self.subject.split()) < 2:
            problems.append("subject: name the thing it acts on as he knows it, in a few words (« base preprod du serveur galaius »)")
        if not self.news and (LINK.sub("", self.question).count("?") != 1 or not self.question.endswith("?")):
            problems.append("question: ask him ONE thing, ending with « ? »")
        if len(self.files) > NEWS_FILES_MAX:
            problems.append(f"files: {len(self.files)}, {NEWS_FILES_MAX} at most in one news")
        problems += self._unclear_kind()
        for letter, option in zip(QUESTION_LETTERS, self.answers):
            if option.cost is None or not any(char.isalnum() for char in option.cost) or "?" in option.cost:
                problems.append(f"option {letter} cost: what picking it costs him: money, or what he has to do, « rien » when nothing")
        if not self.news and (words := len(self.question.split())) > QUESTION_WORDS:
            problems.append(f"question: {words} words, {QUESTION_WORDS} at most: one short sentence")
        problems += [f"option {letter} consequence: {len(option.consequence)} characters, {EFFECT_MAX} at most: it stands under the answer, in one short line"
                     for letter, option in zip(QUESTION_LETTERS, self.answers) if len(option.consequence) > EFFECT_MAX]
        said = " ".join([self.subject or "", self.question, self.reason, self.explanation or "", *(f"{option.label} {option.consequence} {option.cost or ''}" for option in self.answers)])
        if not self.news and (tried := next(filter(None, map(about_our_tests, self._parts)), None)):
            problems.append(f"{NOT_HIS} (« {tried} »)")
        languages = {language for part in self._parts if (language := spoken(part))}
        if len(languages) > 1:
            problems.append("two languages on one card: write it whole in the one he writes to you")
        if found := INTERNAL_ID.search(said):
            problems.append(f"« {found.group()} » is an internal id he does not know: name the thing itself (its file, screen, server or account)")
        if found := AGENT_TALK.search(said):
            problems.append(f"« {found.group()} » is how agents name each other: say what it does for him, in his words")
        if told := self._times_told:
            problems.append(f"{', '.join(f'« {words} »' for words in told)}: no time estimate, day nor hour on a card. Say what is done, what is not, what he has to "
                            "do; the hour of his own meeting, opening hours, expiry or bill passes")
        return tuple(problems)

    def _unclear_kind(self) -> list[str]:
        """Why he could not tell whether a picture on this card answers or is only shown."""
        drawn = [option.picture is not None for option in self.answers]
        if self.news:
            return [] if self.kind in (None, "shown") else ["kind: a news is only shown"]
        if self.kind == "shown":
            return ["kind: a question asks something; what he only looks at is told (tell_owner)"]
        if self.kind == "approve":
            return [f"files: {len(self.files)}, an approval shows exactly one: the thing he accepts or has changed (several to accept together: one board or one PDF of them)"] \
                if len(self.files) != 1 or any(drawn) else []
        if self.kind == "several" and not all(drawn):
            return ["options: to keep several, each is its own picture"]
        if any(drawn) and not all(drawn):
            return ["options: some have a picture and some do not: give each its own (« none of them » is always on the card, never an option)"]
        if any(file.is_picture for file in self.files):
            if self.kind is None:
                return ["kind: it shows pictures: say what he does with them, « one » (he picks one), « several » (he keeps those he wants) or « approve » (he accepts one thing or has it changed)"]
            if not any(drawn):
                return ["options: it shows pictures and no answer is one of them, he cannot tell what a press on them does: give each option its own `picture`, or « approve » with one file"]
        return []

    @property
    def _parts(self) -> tuple[str, ...]:
        """Its texts as his card shows them, each read alone: an answer is its label and what it does."""
        return (self.subject or "", self.question, *(f"{option.label}. {option.consequence}" for option in self.answers), self.reason, self.explanation or "")

    @property
    def _times_told(self) -> tuple[str, ...]:
        """The times its card would tell him (`times_told`), an answer's read with what the card is about."""
        subject = self.subject or ""
        parts = [(subject, ""), (self.question, subject), (self.reason, subject), (self.explanation or "", subject),
                 *((f"{option.label}. {option.consequence}. {option.cost or ''}", f"{subject} {self.question}") for option in self.answers)]
        return tuple(dict.fromkeys(words for part, about in parts for words in times_told(part, about)))

    @computed_field
    @property
    def language(self) -> Literal["fr", "en"] | None:
        """The language it is written in (`spoken`), None when its words do not tell: every word its card adds is in it."""
        return spoken(" ".join((self.question, self.subject or "", *(f"{option.label} {option.consequence}" for option in self.answers))))

    @property
    def _about(self) -> frozenset[str]:
        """What it is about: its subject's, its question's and its answers' own words, folded (accents, endings)."""
        said = " ".join((self.subject or "", self.question, *(option.label for option in self.answers)))
        plain = "".join(char for char in normalize("NFD", said.casefold()) if not combining(char))
        return frozenset(word[:5] for word in re.findall(r"[a-z0-9]{3,}", plain) if word not in _EMPTY)

    def same_thing(self, other: "OwnerQuestion") -> bool:
        """Whether `other` puts the same thing to him in other words: they share `SAME_SHARE` of the shorter one's own words.
        News and questions are never one another's."""
        if self.news is not other.news:
            return False
        mine, theirs = self._about, other._about
        return len(mine & theirs) >= max(2, SAME_SHARE * min(len(mine), len(theirs)))

    def brings_more(self, other: "OwnerQuestion") -> bool:
        """Whether it comes with a file `other` did not, or explains what `other` only said: the same news told again is then told, in
        `other`'s place."""
        return not {file.key for file in self.files} <= {file.key for file in other.files} or (self.explanation is not None and other.explanation is None)

    @property
    def shown(self) -> Self:
        """It as every one of his screens shows it (`QuestionOption.shown`)."""
        return self.model_copy(update={name: tuple(option.shown for option in getattr(self, name)) for name in ("options", "more_options")})

    @property
    def news(self) -> bool:
        return self.criticality == NEWS

    @property
    def short(self) -> str:
        return self.id[:8]

    @property
    def answer_id(self) -> str:
        """The id his answer is sent and recorded under: the same for every tap, so a retry never answers twice."""
        return str(uuid5(_ANSWERS, self.id))

    def answer_text(self, answer: QuestionAnswer) -> str:
        """His answer as the run reads it: which question, then what he picked (« B : label (effect) », several joined by « + ») and his
        own words. Raises ValueError for an answer the question does not take."""
        asked, words = f"[question {self.short}] « {self.question} » →", [f"« {answer.text} »"] if answer.text is not None else []
        if answer.none:
            if not any(option.picture for option in self.answers):
                raise ValueError("this question shows no picture to refuse")
            return f"{asked} {', '.join((_NONE_FITS[self.language or 'fr'], *words))}"
        if answer.options and self.kind != "several":
            raise ValueError("this question takes one answer")
        kept = answer.options or (() if answer.option is None else (answer.option,))
        if any(at >= len(self.answers) for at in kept):
            raise ValueError(f"this question has {len(self.answers)} options")
        said = self._named(sorted(kept))
        return f"{asked} {', '.join(([said] if said else []) + words)}"

    def _named(self, kept: Iterable[int]) -> str:
        """The answers at `kept` as the run reads them."""
        return " + ".join(f"{QUESTION_LETTERS[at]} : {self.answers[at].label} ({self.answers[at].consequence})" for at in kept)

    def picked_by(self, answer: str | None) -> bool:
        """Whether `answer` (`answer_text`) picks among its answers and says no more, so the question is over: he neither refused them
        all, nor asked for a change, nor added words."""
        said = (answer or "").partition(f"« {self.question} » → ")[2]
        kept = [at for at in range(len(self.answers)) if self._named([at]) in said]
        return bool(kept) and said == self._named(kept) and not (self.kind == "approve" and kept != [0])


class SettledQuestion(BaseModel):
    """A question of a run that waits no more, kept on its record: what the next one on the same thing is refused with."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    question: OwnerQuestion
    at: float = Field(default_factory=time)
    #: His answer as its run read it (`OwnerQuestion.answer_text`); None: withdrawn, he answered nothing.
    answer: str | None = None
    #: The option its agent took in his place, by its place in `question.answers`, written by the agent itself when it closed
    #: its question that way: what his card then says was decided, and what « change » lets him answer otherwise. None: he
    #: answered, or it was withdrawn with nothing decided. Never beside `answer`.
    decided: int | None = Field(default=None, ge=0, exclude_if=lambda value: value is None)

    @model_validator(mode="after")
    def _decided_of_its_question(self) -> Self:
        if self.decided is not None and (self.answer is not None or self.decided >= len(self.question.answers)):
            raise ValueError("decided names one answer of the question, and only where he gave none")
        return self


class QuestionRead(WireRequest):
    """`POST /v1/workspaces/{workspace}/questions/read`: a question not shown yet, read cold by a small model, with what was
    already put to him in that conversation."""

    question: OwnerQuestion
    earlier: tuple[OwnerQuestion, ...] = Field(default=(), max_length=20)


class QuestionVerdict(BaseModel):
    """What the cold reader says of a question. `fault` None: he can answer it. `not_his`: about our own work; `unclear`: a
    person outside the work cannot tell what it asks or what he gains or loses; `effect`: an answer's label and what it does
    disagree; `same`: `earlier[same]` already asked it."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    fault: Literal["not_his", "unclear", "effect", "same"] | None = None
    #: One line for the asking agent: what to change.
    why: str = Field(default="", max_length=400)
    same: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def _names_the_earlier(self) -> Self:
        if (self.fault == "same") != (self.same is not None):
            raise ValueError("`same` names the earlier question, and only then")
        return self

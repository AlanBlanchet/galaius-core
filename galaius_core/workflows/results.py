"""What an agent hands over as its last act, for the person it works for: a summary he reads and the files it made, each under a
name for him (owner 2026-12-30: « je veux essentiellement voir les médias et tout ce qui a été généré... Ou alors des résumés par
agents »). Its report stays the other agents'. Read off its run's record, so it is there with its computer off."""

import re
from time import time
from typing import Annotated, Self

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator

from galaius_core.locale import Locale
from galaius_core.workflows.contracts import FILE_KEY
from galaius_core.workflows.questions import AGENT_TALK, INTERNAL_ID, LINK, NEWS_FILES_MAX, spoken
from galaius_core.workflows.times import times_told

#: Words of one summary, at most: two or three sentences.
SUMMARY_WORDS = 60
#: Characters of a file's name for him, at most.
FILE_NAME_MAX = 60
#: What each kind of word a person outside the work cannot read is, for the agent refused with it.
_NOT_FOR_HIM: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(rf"{LINK.pattern}|\bwww\.\S+|\b[\w.+-]+@[\w-]+\.\w+"), "an address: say what it is"),
    (re.compile(r"(?<![^\s«(\"'])(?:~|\.[\w.-]*)?/[\w.-]+(?:/[\w.-]*)*|"
                r"(?i:\b[\w-]+\.(?:png|jpe?g|webp|gif|svg|avif|pdf|mp[34]|mov|webm|wav|ogg|flac|m4a|glb|blend|pptx?|docx?|xlsx?|csv|json|md|txt|html?|css|py|tsx?|jsx|rs|sh|toml|ya?ml|zip)\b)"),
     "a file's place or file name: say what the file is"),
    (re.compile(r"`[^`]*`?|\b\w+\(\)|(?<![\w-])--[a-z][\w-]*|\b[a-z0-9]+(?:_[a-z0-9]+)+\b"), "code: say what it does for him"),
    (INTERNAL_ID, "an internal id he does not know: name the thing itself"),
    (AGENT_TALK, "how agents name each other: say what was done"),
    (re.compile(r"\b(?:PASS(?:ED)?|FAIL(?:ED)?|PARTIAL|BLOCKED|DONE)\b|(?i:\b(?:commits?(?! to\b)|worktrees?|pull requests?|mergée?s?|refactor(?:ing|ed)?)\b)"),
     "a word of the trade: say what came out"),
)


def not_for_him(text: str) -> tuple[str, ...]:
    """Why he could not read `text`: each word of it that is an address, a file's place, code, an id or a word of the trade, and each
    time it tells."""
    found = [f"« {match.group().strip()} » is {what}" for pattern, what in _NOT_FOR_HIM if (match := pattern.search(text))]
    if told := times_told(text):
        found.append(f"{', '.join(f'« {words} »' for words in told)}: no time estimate, day nor hour")
    return tuple(found)


class ResultFile(BaseModel):
    """A file an agent hands over, kept by its run under `key` like a news' (`NewsFile`)."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    key: str = Field(pattern=FILE_KEY)
    #: Its name for him (« La vidéo »), the only one he reads.
    name: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=FILE_NAME_MAX, pattern=r"^[^\r\n]*$")]
    #: Its file name, what a saved copy is called.
    file: str = Field(min_length=1, max_length=200)
    size: int | None = Field(default=None, ge=0)


class RunResult(BaseModel):
    """What one run made and what came out of it, in his words. What a NEW one must say is `unclear`'s; a record another version
    wrote still reads."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    at: float = Field(default_factory=time)
    #: One paragraph: what he wanted, what came out, what is still wrong or missing when something is.
    summary: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
    #: In its agent's order.
    files: tuple[ResultFile, ...] = ()

    @field_validator("summary")
    @classmethod
    def _one_paragraph(cls, summary: str) -> str:
        return " ".join(summary.split())

    def unclear(self, language: Locale | None) -> tuple[str, ...]:
        """Why it is not kept for a person whose app is in `language` (None: not known); empty when it is clear."""
        problems = [f"summary: {problem}" for problem in not_for_him(self.summary)]
        if (words := len(self.summary.split())) > SUMMARY_WORDS:
            problems.append(f"summary: {words} words, {SUMMARY_WORDS} at most: what he wanted, what came out, what is missing if something is")
        if len(self.files) > NEWS_FILES_MAX:
            problems.append(f"files: {len(self.files)}, {NEWS_FILES_MAX} at most")
        problems += [f"files: the name « {file.name} »: {problem}" for file in self.files for problem in not_for_him(file.name)]
        if language is not None and (said := next((said for text in (self.summary, *(file.name for file in self.files))
                                                   if (said := spoken(text)) is not None and said != language.value), None)):
            problems.append(f"language: his app is in {'French' if language is Locale.FR else 'English'}, the summary and every file's name are too")
        return tuple(problems)

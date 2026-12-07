"""The one status table: every word a client shows has its words in both languages, and a word said about a number of
things has both its forms; a word missing its text, or text for a word outside the set, refuses to import."""

from typing import get_args

import pytest

from galaius_core import STATUS_TEXT, Locale, StatusWord


def test_every_word_has_its_text_in_both_languages() -> None:
    assert tuple(STATUS_TEXT) == get_args(StatusWord)
    blank = [word for word, text in STATUS_TEXT.items() if not all(text.label) or not all(text.meaning) or (text.next is not None and not all(text.next))]
    assert blank == []


@pytest.mark.parametrize(("word", "locale", "said"), [("stopped", Locale.FR, "Arrêtée"), ("stopped", Locale.EN, "Stopped"), ("needs-you", Locale.FR, "Vous attend")])
def test_a_word_is_said_in_its_reader_language(word: StatusWord, locale: Locale, said: str) -> None:
    assert STATUS_TEXT[word].say(locale) == said


def test_the_plan_word_never_reads_as_his_own_subscriptions() -> None:
    """« Non abonné » (no Galaius plan) read beside an Abonnements tab listing his vendor subscriptions and API keys: the plan's
    words name the plan, never the subscription word that tab uses."""
    text = STATUS_TEXT["not-subscribed"]
    said = " ".join((*text.label, *text.meaning)).casefold()
    assert "abonné" not in said and "subscribed" not in said
    assert "formule" in text.label[1].casefold() and "plan" in text.label[0].casefold()
    # A cancelled plan reads it too: never « yet ».
    assert "encore" not in said and "yet" not in said

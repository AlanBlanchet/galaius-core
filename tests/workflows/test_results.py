"""`RunResult`: the summary an agent leaves its person, in his app's language, without an address, code, an id nor a word of the trade."""

import pytest

from galaius_core import SUMMARY_WORDS, Locale, ResultFile, RunResult

SAID = "Tu voulais une vidéo du thème Raccord. Elle est faite, avec son livre de 12 pages. Il manque la musique, que tu n'as pas encore choisie."
KEY = f"{1:020x}.mp4"


def _file(name: str) -> ResultFile:
    return ResultFile(key=KEY, name=name, file="raccord.mp4", size=12)


@pytest.mark.parametrize("said", [
    SAID, " ".join(["mot"] * SUMMARY_WORDS), "Tes image(s) coûtent 10 €/mois, en noir et/ou blanc, sur ton site exemple.fr.", "Node.js est à jour sur ton serveur : les pages s'ouvrent.",
    "La facture du 12/10/2026 est corrigée.",
])
def test_a_summary_he_can_read_is_kept(said):
    result = RunResult(summary=said, files=(_file("La vidéo"),))
    assert result.unclear(Locale.FR) == () and RunResult.model_validate_json(result.model_dump_json()) == result


@pytest.mark.parametrize(("said", "why"), [
    pytest.param("The video you wanted is done and it is in your files.", "his app is in French", id="another language"),
    pytest.param(" ".join(["mot"] * (SUMMARY_WORDS + 1)), "61 words", id="61 words"),
    *(pytest.param(f"La vidéo est faite : {word} est à jour.", why, id=word) for word, why in (
        ("https://exemple.fr/a", "an address"), ("www.exemple.fr", "an address"), ("alan@exemple.fr", "an address"),
        ("~/.galaius/out/book.pdf", "place"), ("/srv/data", "place"), (".worktrees/raccord", "place"), ("raccord.mp4", "file name"),
        ("`render`", "code"), ("render_all", "code"), ("render()", "code"), ("--fast", "code"),
        ("c868d31ab4", "internal id"), ("le commit", "trade"), ("PASS", "trade"), ("app-engineer", "agents name"), ("demain", "no time"))),
])
def test_a_summary_he_could_not_read_is_refused_with_why(said, why):
    assert why in " ".join(RunResult(summary=said).unclear(Locale.FR))


@pytest.mark.parametrize(("name", "why"), [("raccord.mp4", "file name"), ("The book of the theme", "his app is in French")])
def test_a_file_is_named_for_him(name, why):
    assert why in " ".join(RunResult(summary=SAID, files=(_file(name),)).unclear(Locale.FR))


def test_a_language_not_known_refuses_neither():
    assert RunResult(summary="The video is done and it is in your files.").unclear(None) == ()

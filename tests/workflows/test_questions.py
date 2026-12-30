"""`OwnerQuestion`: one line naming what it is about, 2-4 one-line options each with what it costs him, a reason from the closed
critical set, no internal id; his answer — an option or his own words, on every card — reads back as one line."""

import pytest
from pydantic import ValidationError

from galaius_core import CRITICALITIES, NewsFile, OwnerQuestion, QuestionAnswer, QuestionOption, QuestionVerdict, SettledQuestion

OPTIONS = ({"label": "Supprimer", "consequence": "la base repart vide", "cost": "tu te reconnectes"},
           {"label": "Garder", "consequence": "rien ne change", "cost": "rien"})


def _question(**changes) -> OwnerQuestion:
    return OwnerQuestion(**{"subject": "base de données preprod (serveur galaius)", "question": "Supprimer la base preprod ?", "options": OPTIONS, "recommended": 1, "criticality": "destructive",
                            "reason": "irréversible", **changes})


@pytest.mark.parametrize("changes", [
    pytest.param({"criticality": "style"}, id="not-critical"),
    pytest.param({"recommended": 2}, id="recommends-no-option"),
    pytest.param({"question": "Supprimer ?\nVraiment ?"}, id="two-lines"),
    pytest.param({"options": OPTIONS[:1]}, id="one-option"),
    pytest.param({"options": (OPTIONS[0], OPTIONS[0])}, id="same-label-twice"),
])
def test_a_question_the_owner_could_not_answer_in_one_tap_is_refused(changes):
    with pytest.raises(ValidationError):
        _question(**changes)


@pytest.mark.parametrize(("answer", "reads"), [
    pytest.param(QuestionAnswer(option=1), "→ B : Garder (rien ne change)", id="option"),
    pytest.param(QuestionAnswer(text="garde-la jusqu'à lundi"), "→ « garde-la jusqu'à lundi »", id="custom"),
    pytest.param(QuestionAnswer(text="mot " * 3000), f"→ « {('mot ' * 3000).strip()} »", id="custom-long-kept-whole"),
])
def test_his_answer_reads_as_one_line_naming_the_question(answer, reads):
    question = _question()
    assert question.answer_text(answer) == f"[question {question.short}] « Supprimer la base preprod ? » {reads}"


def test_an_option_the_question_did_not_offer_is_refused():
    with pytest.raises(ValueError):
        _question().answer_text(QuestionAnswer(option=3))


def test_a_question_an_older_galaius_asked_still_reads_and_takes_his_own_words():
    """« Autre » ends every card (owner 2026-11-07); a record whose question refused it (2026-11-12: « Non envoyé : réessayez »)
    or carries no subject nor costs still shows its card and takes his words, with or without line breaks."""
    old = OwnerQuestion.model_validate({"id": "a" * 32, "question": "Supprimer ?", "recommended": 0, "allow_custom": False, "criticality": "destructive",
                                        "reason": "r", "options": [{"label": "Oui", "consequence": "x"}, {"label": "Non", "consequence": "y"}]})
    assert old.subject is None and old.answer_text(QuestionAnswer(text="ligne un\nligne deux")).endswith("→ « ligne un\nligne deux »")


# Owner 2026-11-12 « I don't understand what the question is about. You must make your questions more concret if you want
# something from me »: a NEW question names what it acts on and each answer's cost, asks one thing, carries no internal id
# nor agent talk (tester questions r1 probe rows).
@pytest.mark.parametrize("changes", [
    pytest.param({"subject": None}, id="names-nothing"),
    pytest.param({"subject": "renommage"}, id="one-word-subject"),
    pytest.param({"options": ({"label": "Supprimer", "consequence": "la base repart vide"}, OPTIONS[1])}, id="option-without-cost"),
    pytest.param({"options": ({"label": "Supprimer", "consequence": "la base repart vide", "cost": "?"}, OPTIONS[1])}, id="cost-placeholder"),
    pytest.param({"question": "Community agent « T » asks for the browser signed in on the site lent to it"}, id="not-a-question"),
    pytest.param({"question": "Supprimer la base preprod ?  Et le cache ?"}, id="two-questions"),
    pytest.param({"question": "Lancer 0c62da1e sur galaius ?"}, id="internal-id"),
    pytest.param({"question": "Relancer ABCDEF12 ?"}, id="upper-hex"),
    pytest.param({"question": "Déployer le commit 9530592 ?"}, id="named-short-sha"),
    pytest.param({"reason": "source entry 2045a5d9-42ae-4d21-8c82-7b3b9c70ca0d"}, id="uuid-in-reason"),
    pytest.param({"question": "Le community agent « Ui ux tester » peut-il avoir le navigateur ?"}, id="community-agent"),
    pytest.param({"question": "Le backend-engineer peut-il redémarrer le serveur ?"}, id="role-slug"),
])
def test_a_question_he_could_not_understand_cold_is_unclear(changes):
    assert _question(**changes).unclear()


@pytest.mark.parametrize("changes", [
    pytest.param({}, id="the-example"),
    pytest.param({"question": "Payer 15000fcfa pour le serveur ?"}, id="amount-and-unit"),
    pytest.param({"subject": "couleur #ffaa0033 du bouton"}, id="css-colour"),
    pytest.param({"subject": "facture 2031bd4 de Fournil Exemple"}, id="invoice-ref"),
    pytest.param({"question": "Quelle clé example.ai Camille utilise-t-elle sur son PC Windows ?", "subject": "clé example.ai du PC de Camille"}, id="named-key-and-pc"),
])
def test_a_concrete_question_is_clear(changes):
    assert _question(**changes).unclear() == ()


# Owner 2026-12-23 « Stop talking about time also, you don't have a great notion of it »: each line one his agents wrote, or its French twin.
@pytest.mark.parametrize(("line", "told"), [
    ("Nothing is live yet, more within 3 hours", "3 hours"), ("Each fix waits 15-35 minutes", "15-35 minutes"), ("Live at 1:04 your time", "1:04"),
    ("Corrigé à 18h30", "18h30"), ("The fix reaches you by tomorrow", "by tomorrow"), ("The fix comes soon", "soon"), ("Still open, ETA unknown", "ETA"),
    ("Prêt d'ici demain", "d'ici demain"), ("La suite arrive bientôt", "bientôt"), ("Réponse sous 48h", "48h"), ("Prêt dans deux ou trois jours", "dans deux ou trois jours"),
    ("Encore une demi-heure de travail", "une demi-heure"), ("C'est fait dans la minute", "dans la minute"), ("La correction est en ligne demain", "demain"),
    ("Ta réunion est notée. La correction arrive à 18h", "18h"),
    # a day alone
    ("The popup works tomorrow", "tomorrow"), ("Two screens were fixed today", "today"), ("More news tonight", "tonight"), ("The phone view comes this week", "this week"),
    ("The rest is for next week", "next week"), ("La suite demain", "demain"), ("Deux écrans corrigés aujourd'hui", "aujourd'hui"), ("Je regarde ce soir", "ce soir"),
    ("Le menu arrive cette semaine", "cette semaine"), ("Le reste après-demain", "après-demain"),
    # a deadline
    ("The popup is fixed by Monday", "by Monday"), ("The menu is out before the 28th", "before the 28th"), ("The rest by December 28", "by December 28"),
    ("The page is due Friday", "due Friday"), ("The menu is ready on Monday", "ready on Monday"), ("Done by the end of the month", "by the end of the month"),
    ("Le popup est corrigé d'ici lundi", "d'ici lundi"), ("Le menu arrive avant le 28", "avant le 28"), ("La page avant le 3 janvier", "avant le 3 janvier"),
    ("Le menu est prêt pour lundi", "prêt pour lundi"), ("Fini avant la fin du mois", "avant la fin du mois"),
    ("Your meeting is on Monday, the page works by Friday", "by Friday"), ("Ta réunion est lundi, le menu arrive avant vendredi", "avant vendredi"),
    # a work, whatever word of his stands beside it
    ("The Meetings panel opens in 2 hours", "2 hours"), ("The new feature opens in 2 hours", "2 hours"), ("The calendar opens in 2 hours", "2 hours"),
    ("The menu opens at 18:00", "18:00"), ("The fix for your meeting is in 2 hours", "2 hours"), ("The delivery for your meeting is in 2 hours", "2 hours"),
    ("Le panneau des réunions ouvre dans 2 heures", "2 heures"), ("L'agenda ouvre dans 2 heures", "2 heures"), ("La fonction est ouverte dans 2 heures", "2 heures"),
    ("La livraison pour ta réunion est dans 2 heures", "2 heures"), ("L'onglet réunions est ouvert à 18h", "18h"),
    # an estimate beside a fact of his own
    ("Your meeting is at 14:00 and the fix lands within 3 hours", "3 hours"), ("The fix takes 2 hours, your meeting is at 14:00", "2 hours"),
    ("The fix comes in 40 minutes for your meeting at 14:00", "40 minutes"), ("The meeting page is live at 18:30", "18:30"), ("The meeting fix needs an hour", "an hour"),
    ("The shop closes at 18:00, the new menu is ready tomorrow", "tomorrow"), ("Your domain expires in 3 days, the renewal page works soon", "soon"),
    ("12 hours billed to Martin, the PDF is done by tomorrow", "by tomorrow"), ("Ta réunion est à 14h et la correction arrive dans 2 heures", "2 heures"),
    ("La pharmacie ouvre à 9h, le menu est prêt ce soir", "ce soir"), ("Ton nom expire dans 3 jours mais la page prend 45 minutes", "45 minutes"),
    ("Facturer 12 heures à Martin, le PDF est prêt demain", "demain"), ("La page des factures est corrigée à 18h30", "18h30"), ("Ta réunion est à 14h, le menu revient à 16h", "16h"),
    # a day told beside a thing, or of a work on it
    ("It is ready today.", "today"), ("today's delivery is late", "today"), ("live tomorrow, today's page stays until 5 pm", "tomorrow"),
    ("live tomorrow, today's page stays until 5 pm", "5 pm"), ("today's page fix is late", "today"), ("today's 18h version is late", "18h"),
    ("La page date d'aujourd'hui", "aujourd'hui"), ("today's report is late", "today"), ("Le rapport d'aujourd'hui est en retard", "aujourd'hui"),
    ("today's version's release slipped", "today"),
])
def test_a_card_telling_a_time_is_refused_with_its_words(line, told):
    news = {"criticality": "news", "options": (), "recommended": 0, "reason": "OK"}
    cards = [_question(**news, question=line), _question(**{**news, "question": "OK", "reason": line}), _question(**{**news, "question": "OK", "subject": line}),
             *(_question(options=({**OPTIONS[0], part: line}, OPTIONS[1])) for part in ("label", "consequence", "cost"))]
    for card in cards:
        assert any(f"« {told} »" in problem and "no time estimate" in problem for problem in card.unclear()), card


@pytest.mark.parametrize("line", [
    "Ta réunion avec M. Martin est à 14h30", "Your meeting with Martin starts at 2 pm", "La pharmacie est ouverte de 9h à 18h", "The shop closes at 18:00",
    "Ton domaine expire dans 3 jours", "Facturer 12 heures à Martin", "Répondre à Martin le 26 décembre 2026", "Vérifié toutes les 10 minutes",
    "It costs 60 € an hour", "Version 0.72.2 is live", "The words « within 3 hours » are gone", "Il se ferme as soon as it opens", "You spent 12 € today",
    "Your meeting with Martin is at 14:00", "Your meeting with Ada and Léo is at 14:00 and lasts one hour", "Your 14:00 meeting is confirmed", "Tomorrow at 2 pm, meeting with Martin",
    "Today's meeting with Martin is cancelled", "La réunion de demain est annulée", "Demain à 14h : réunion avec Martin", "Ta réunion avec Martin, le fleuriste, est à 14h",
    "La boutique en ligne est ouverte de 9h à 12h et de 14h à 18h", "The notes are ready for your meeting at 14:00", "Your meeting about the delivery is tomorrow", "Ta carte expire demain", "You asked for it this morning",
    "Your meeting with Martin is on Monday at 14:00", "Your meeting is moved to before Friday", "Send your notes before Monday's meeting", "Your meeting opens in 2 hours",
    "Your domain expires before the 28th", "Pay the invoice before the 28th", "The quote is for the 28th", "The fix came before the 2nd screen",
    "Ta réunion avec Martin est avant lundi", "Ta réunion commence dans 2 heures", "Ta réunion est prévue pour lundi", "Payer la facture avant le 28", "Le devis est daté du 28 décembre",
    "Support 24h/24", "Le site compte 3 pages, au format 16/9",
    # Owner 2026-12-29 « i asked to be notified, not in the chat, but through our system »: a thing as it stands now is no day told.
    "against 46 % in today's draft", "La version d'aujourd'hui montre 46 %.", "today's small screen",
    "46 % dans le brouillon d'aujourd'hui", "Today's screens fix the overlap", "The numbers are in today's report", "Today’s version fixes the menu",
])
def test_a_fact_of_his_own_is_no_estimate(line):
    assert not any("no time estimate" in problem for problem in _question(criticality="news", options=(), recommended=0, question=line).unclear())


def test_the_answers_of_a_question_about_his_meeting_may_name_its_hour():
    moved = _question(subject="Réunion avec Martin", question="On la déplace ?", options=({"label": "Oui, à 15 h", "consequence": "Martin est prévenu", "cost": "rien"}, OPTIONS[1]))
    assert moved.unclear() == ()
    late = _question(subject="Réunion avec Martin", question="On la déplace ?", options=({"label": "Oui", "consequence": "la page est prête dans 2 heures", "cost": "rien"}, OPTIONS[1]))
    assert any("« 2 heures »" in problem for problem in late.unclear())


def test_its_answer_id_is_stable_and_its_own():
    first, second = _question(), _question()
    assert first.answer_id == OwnerQuestion.model_validate(first.model_dump(mode="json")).answer_id != second.answer_id


# Owner 2026-12-21 « You do understand that these quetions just make no sens for a user ? »: the five cards one conversation put to
# him in two hours, each about a test of our own (names changed).
OUR_TESTS = (
    ("Drive partagé: essai du garde sur ton vrai Drive", "Je peux essayer le garde de suppression sur ton vrai Drive, dans un dossier de test: lequel choisis-tu ?",
     (("Je crée le dossier de test", "Tu crées un dossier vide, tu me dis son nom, et j'y fais l'essai: rien d'autre n'est touché."), ("Pas d'essai réel", "Le garde reste vérifié seulement sur le Drive simulé."))),
    ("Drive pro, dossier « Client Martin »", "Veux-tu que je teste le nouveau garde d'écriture sur ton vrai Drive, dans un dossier d'essai que je supprime ensuite ?",
     (("Oui, dossier d'essai", "Je crée un dossier d'essai, j'y teste l'écriture, puis je le mets à la corbeille."), ("Non, tests simulés seulement", "Le garde reste vérifié par 45 tests sur Drive simulé."))),
    ("Dossier « Client Martin » sur ton Drive pro", "Les agents peuvent-ils faire un test d'écriture dans le dossier Client Martin de ton Drive pro, et ranger ensuite l'ancien devis aux archives ?",
     (("Oui, test et archivage", "Un fichier d'essai est créé puis supprimé dans le dossier, et l'ancien devis passe aux archives."), ("Non, rien sur le vrai Drive", "Le garde reste vérifié sur copie seulement."))),
    ("Dossier du projet Client Martin dans ton Drive pro", "Je fais un test d'écriture dans le dossier Client Martin de ton Drive pro (pas ton Drive perso) ?",
     (("Oui, test + archivage", "Je crée puis supprime un fichier test dans ce dossier, et je range l'ancien devis."), ("Non", "Rien n'est écrit dans ton Drive."))),
    ("Dossier Martin dans ton Drive pro : test du garde et archivage du devis", "Je fais un test d'écriture dans ton Drive pro et j'archive le devis MARTIN-01 ?",
     (("Oui, test et archivage", "Le garde est essayé sur le vrai Drive et le devis passe dans Archives."), ("Test seul", "Le garde est essayé sur le vrai Drive, le devis reste où il est."))),
)


def _asked(subject: str, question: str, options, **changes) -> OwnerQuestion:
    return _question(subject=subject, question=question, recommended=0, criticality="prod", reason="Écriture dans ton Drive.",
                     options=[{"label": label, "consequence": what, "cost": "rien"} for label, what in options], **changes)


@pytest.mark.parametrize("card", OUR_TESTS)
def test_a_question_about_our_own_tests_is_not_his(card):
    assert any("not his to answer" in problem for problem in _asked(*card).unclear())


@pytest.mark.parametrize("changes", [
    pytest.param({"question": "Google garde ton app en mode test : la publier pour que Drive reste connecté ?", "subject": "Accès Google Drive de ton compte pro"}, id="google-test-mode"),
    pytest.param({"question": "Envoyer le devis à ton client ?", "subject": "Devis « Tests de couleurs »"}, id="his-own-document"),
    pytest.param({"question": "Appuyer sur « Publier » sur https://console.example.com/auth?project=1 ?", "subject": "Accès Google Drive"}, id="address-with-a-question-mark"),
])
def test_the_word_test_alone_is_no_fault(changes):
    assert _question(**changes).unclear() == ()


@pytest.mark.parametrize(("changes", "fault"), [
    pytest.param({"question": "Do you want to delete the staging database now?"}, "two languages", id="english-question-french-answers"),
    pytest.param({"question": "Supprimer la base " + "très " * 30 + "?"}, "at most", id="past-one-short-sentence"),
])
def test_a_card_is_one_short_question_in_one_language(changes, fault):
    assert any(fault in problem for problem in _question(**changes).unclear())


def test_the_same_thing_in_other_words_is_the_same_question():
    """Five runs asked it in two hours: each later one is the same thing as one put before it."""
    first, *later = [_asked(*card) for card in OUR_TESTS]
    assert all(any(question.same_thing(earlier) for earlier in [first, *later[:place]]) for place, question in enumerate(later) if place != 1)
    assert not _question().same_thing(first)
    assert not _question(criticality="news", options=(), question="La base preprod est supprimée.").same_thing(_question())


def test_a_verdict_names_the_earlier_question_only_when_it_is_the_same():
    assert QuestionVerdict(fault="same", same=0).same == 0
    for wrong in ({"fault": "same"}, {"fault": "unclear", "same": 0}):
        with pytest.raises(ValidationError):
            QuestionVerdict(**wrong)


@pytest.mark.parametrize(("cost", "shown"), [("rien", None), ("Rien.", None), ("0 €", None), ("nothing", None), ("aucun frais", None), ("2 minutes", "2 minutes"),
                                             ("0,15 $ par mois", "0,15 $ par mois"), ("rien aujourd'hui, 9 € en janvier", "rien aujourd'hui, 9 € en janvier"), (None, None)])
def test_a_cost_of_nothing_is_no_line_on_his_card(cost, shown):
    options = ({"label": "Oui", "consequence": "c'est fait", "cost": cost}, {"label": "Non", "consequence": "rien ne change", "cost": cost})
    assert [option.cost for option in _question(options=options).shown.options] == [shown, shown]


def test_a_card_says_its_language():
    assert _question().model_dump(mode="json")["language"] == "fr"
    assert _question(question="Do you want to delete the old database?", subject="the staging database", options=(
        {"label": "Yes", "consequence": "the database is empty again", "cost": "nothing"}, {"label": "No", "consequence": "nothing changes", "cost": "nothing"})).language == "en"


def _file(number: int) -> dict:
    return {"key": f"{number:020x}.pdf", "name": f"Chart {number}.pdf", "size": 1024 + number}


def test_a_news_carries_its_files_and_one_without_reads_as_before():
    """What an older reader keeps and an older writer said: `files` is left out when there are none, a field a newer one adds is ignored."""
    plain = _question(criticality="news", options=(), question="The charts are ready.")
    assert plain.files == () and "files" not in plain.model_dump(mode="json")
    ten = _question(criticality="news", options=(), question="The charts are ready.", files=[{**_file(number), "later": 1} for number in range(10)])
    assert OwnerQuestion.model_validate_json(ten.model_dump_json()) == ten and [file.name for file in ten.files][:2] == ["Chart 0.pdf", "Chart 1.pdf"]
    assert not any("files" in problem for problem in ten.unclear())
    assert any("21, 20 at most" in problem for problem in ten.model_copy(update={"files": tuple(ten.files) * 2 + ten.files[:1]}).unclear())
    assert ten.brings_more(plain) and not plain.brings_more(ten) and not ten.brings_more(ten)


@pytest.mark.parametrize("key", ["../../.ssh/id_rsa", "0123", f"{1:020x}.pdf/..", ""])
def test_a_news_file_is_named_by_its_key_alone(key):
    with pytest.raises(ValidationError):
        _question(criticality="news", options=(), files=[{**_file(1), "key": key}])


@pytest.mark.parametrize(("explanation", "refused"), [
    pytest.param("What it is: ten looks for the site.\n\nWhat it changes: one becomes the site's.\n\nWhat you do: open them, answer with a number.", None, id="plain"),
    pytest.param("It will be ready tomorrow.", "tomorrow", id="a-time"),
    pytest.param("The backend-engineer wrote it.", "backend-engineer", id="agent-talk"),
    pytest.param("See commit 9530592a1c.", "9530592a1c", id="an-id"),
    pytest.param("Les dix chartes sont prêtes, tu en gardes une pour le site.", "two languages", id="another-language"),
])
def test_a_news_told_at_length_is_held_to_the_same_words(explanation, refused):
    """Owner 2026-12-24: « I also don't understand the point sometimes... The agent is required to be very clear and pedagogue »."""
    short = _question(criticality="news", options=(), subject="Graphic charts of the site", question="The charts are ready.", reason="You pick the one to build.")
    news = short.model_copy(update={"explanation": explanation})
    said = " ".join(news.unclear())
    assert not said if refused is None else refused in said
    assert news.brings_more(short) and not short.brings_more(news) and not news.brings_more(news) and "explanation" not in short.model_dump()


#: Owner 2026-12-29: « s'il y a un choix à faire à partir d'une image, je dois manuellement écrire laquelle je préfère... ».
PICTURES = tuple(NewsFile(key=f"{number:020x}.png", name=f"style {number}.png") for number in range(1, 7))
SIX = tuple(QuestionOption(label=f"Style {number}", consequence="Il est dessiné ainsi", cost="rien", picture=file.key) for number, file in enumerate(PICTURES, 1))


def _drawn(answers: tuple[QuestionOption, ...], files=PICTURES, **more) -> OwnerQuestion:
    return OwnerQuestion(subject="Personnage du site", question="Quel personnage veux-tu ?", options=answers[:4], more_options=answers[4:], files=files,
                         criticality="public", his_taste=True, reason="C'est ton image", **more)


def test_each_of_six_pictures_is_an_answer_he_presses():
    asked = _drawn(SIX, kind="one")
    assert asked.unclear() == () and len(asked.answers) == 6
    assert "F : Style 6" in asked.answer_text(QuestionAnswer(option=5))
    again = OwnerQuestion.model_validate_json(asked.model_dump_json())
    assert again.answers == asked.answers and again.his_taste


def test_an_earlier_version_reads_a_record_holding_six():
    """What its fields took then: four options, no picture, an unknown key ignored."""
    held = _drawn(SIX).model_dump(mode="json")
    assert len(held["options"]) == 4 and held["criticality"] in CRITICALITIES and held["recommended"] < 4
    assert not {"more_options", "his_taste"} & set(OwnerQuestion(subject="Base preprod", question="La supprimer ?", options=SIX[:2], files=PICTURES, criticality="prod", reason="x").model_dump())


@pytest.mark.parametrize(("answers", "files", "why"), [
    ((*SIX[:5], SIX[5].model_copy(update={"picture": None})), PICTURES, "each has its picture"),
    (SIX[:2], PICTURES[1:], "one of the question's files"),
    ((SIX[0], SIX[1].model_copy(update={"picture": SIX[0].picture})), PICTURES, "its own"),
])
def test_a_picture_that_is_not_there_is_refused(answers, files, why):
    with pytest.raises(ValueError, match=why):
        _drawn(answers, files)


@pytest.mark.parametrize(("settled", "kept"), [
    pytest.param({"decided": 1}, True, id="its agent took the second answer"),
    pytest.param({}, True, id="withdrawn, nothing decided"),
    pytest.param({"decided": 2}, False, id="an answer the question does not have"),
    pytest.param({"decided": 0, "answer": "[question x] A"}, False, id="decided beside his own answer"),
])
def test_a_settled_question_says_which_answer_its_agent_took_in_his_place(settled, kept):
    """What an agent decides without him is a record it writes, never words read in its answer: his card says it, and lets him change it."""
    question = {"question": "Quel personnage pour l'accueil ?", "criticality": "public", "reason": "ton goût",
                "options": [{"label": "Le premier", "consequence": "il accueille"}, {"label": "Le deuxième", "consequence": "il accueille"}]}
    if not kept:
        with pytest.raises(ValidationError):
            SettledQuestion.model_validate({"question": question, **settled})
        return
    read = SettledQuestion.model_validate({"question": question, **settled})
    assert read.decided == settled.get("decided") and ("decided" in read.model_dump(mode="json")) is ("decided" in settled)
    assert SettledQuestion.model_validate(read.model_dump(mode="json")) == read


APPROVAL = {"question": "On garde ce dessin ?", "options": ({"label": "Ça me va", "consequence": "il part sur le site", "cost": "rien"},
                                                           {"label": "À changer", "consequence": "tu dis ce qui doit changer", "cost": "rien"})}


def _kind(kind, answers=SIX[:2], files=PICTURES[:2], **more) -> OwnerQuestion:
    return _question(**{"subject": "personnage du site", "question": "Quel personnage veux-tu ?", "recommended": 0, "options": answers, "files": files, "kind": kind, **more})


PLAIN = tuple(option.model_copy(update={"picture": None}) for option in SIX[:2])


@pytest.mark.parametrize(("asked", "refused"), [
    pytest.param(_kind("one"), None, id="one of two pictures"),
    pytest.param(_kind("one", files=PICTURES), None, id="a picture beside only opens large"),
    pytest.param(_kind("several"), None, id="several"),
    pytest.param(_kind("approve", files=PICTURES[:1], **APPROVAL), None, id="approve one"),
    pytest.param(_kind("one", PLAIN, ()), None, id="words alone"),
    pytest.param(_kind(None, PLAIN, ()), None, id="words alone, no kind said"),
    pytest.param(_kind(None), "kind:", id="pictures and no kind"),
    pytest.param(_kind("one", PLAIN), "no answer is one of them", id="pictures tied to no answer"),
    pytest.param(_kind("one", (SIX[0], PLAIN[1])), "some do not", id="one answer without its picture"),
    pytest.param(_kind("several", PLAIN, ()), "each is its own picture", id="several words"),
    pytest.param(_kind("approve", files=PICTURES[:2], **APPROVAL), "exactly one", id="approve two"),
    pytest.param(_kind("shown"), "tell_owner", id="a question that asks nothing"),
])
def test_a_card_says_what_its_pictures_ask_of_him(asked, refused):
    said = " ".join(asked.unclear())
    assert (said == "") if refused is None else (refused in said)
    assert OwnerQuestion.model_validate_json(asked.model_dump_json()).kind == asked.kind, "a record is read whatever it says"


@pytest.mark.parametrize(("kind", "answer", "reads", "over"), [
    pytest.param("one", {"option": 1}, "B : Style 2 (Il est dessiné ainsi)", True, id="one"),
    pytest.param("one", {"option": 1, "text": "mais en bleu"}, "B : Style 2 (Il est dessiné ainsi), « mais en bleu »", False, id="this one, but change it"),
    pytest.param("several", {"options": [1, 0]}, "A : Style 1 (Il est dessiné ainsi) + B : Style 2 (Il est dessiné ainsi)", True, id="several"),
    pytest.param("several", {"options": [1], "text": "et un autre"}, "B : Style 2 (Il est dessiné ainsi), « et un autre »", False, id="several and his words"),
    pytest.param("several", {"option": 0}, "A : Style 1 (Il est dessiné ainsi)", True, id="one letter typed for several"),
    pytest.param("one", {"none": True}, "aucune ne va", False, id="none"),
    pytest.param("one", {"none": True, "text": "plus rond"}, "aucune ne va, « plus rond »", False, id="none and his words"),
    pytest.param("one", {"text": "plus tard"}, "« plus tard »", False, id="his words"),
    pytest.param(None, {"option": 0}, "A : Style 1 (Il est dessiné ainsi)", True, id="an older question"),
])
def test_each_answer_reads_as_what_he_pressed_and_wrote(kind, answer, reads, over):
    asked = _kind(kind)
    said = asked.answer_text(QuestionAnswer.model_validate(answer))
    assert said == f"[question {asked.short}] « {asked.question} » → {reads}" and asked.picked_by(said) is over


def test_an_approval_asked_to_be_changed_is_not_over():
    asked = _kind("approve", files=PICTURES[:1], **APPROVAL)
    assert asked.picked_by(asked.answer_text(QuestionAnswer(option=0))) and not asked.picked_by(asked.answer_text(QuestionAnswer(option=1)))


@pytest.mark.parametrize(("asked", "answer"), [
    (_kind("one"), {"options": [0, 1]}), (_kind(None), {"options": [0]}), (_kind("several"), {"options": [0, 5]}), (_kind("one", PLAIN, ()), {"none": True}),
])
def test_an_answer_the_question_does_not_take_is_refused(asked, answer):
    with pytest.raises(ValueError):
        asked.answer_text(QuestionAnswer.model_validate(answer))


@pytest.mark.parametrize("answer", [{}, {"option": 0, "options": [1]}, {"option": 0, "none": True}, {"options": [1, 1]}, {"options": [8]}, {"none": True, "options": [0]}, {"text": " "}])
def test_an_answer_that_is_no_one_thing_is_refused(answer):
    with pytest.raises(ValidationError):
        QuestionAnswer.model_validate(answer)

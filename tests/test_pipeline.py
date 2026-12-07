"""Test de bout en bout sur le jeu factice (pytest -q).

Utilise des répertoires temporaires : ne touche pas à data/ ni à artifacts/.
SBERT est exclu car il nécessite le téléchargement du modèle.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config, data_prep, indexing  # noqa: E402
from src.chatbot import PreferenceChatbot  # noqa: E402
from src.engine import Recommender, UserProfile  # noqa: E402
from tests.make_fixture import make  # noqa: E402


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("reco")
    raw = tmp / "raw.csv"
    make().to_csv(raw, index=False)
    config.BOOKS_PARQUET = tmp / "books.parquet"
    config.DATA_PROCESSED = tmp
    config.ARTIFACTS = tmp / "artifacts"
    books = data_prep.build(raw, out=config.BOOKS_PARQUET)
    for b in ["tfidf", "fasttext"]:
        indexing.build(b, write_catalog=(b == "fasttext"))
    return books


def test_cleaning(env):
    assert len(env) == 108                      # 4 lignes invalides rejetées
    assert {"genre_main", "public", "complexity", "pace", "keywords"} <= set(env.columns)
    assert env["complexity"].between(1, 5).all()


@pytest.mark.parametrize("backend", ["tfidf", "fasttext"])
def test_recommend(env, backend):
    rec = Recommender(backend)
    p = UserProfile(description="A psychological story about identity, guilt and a family secret "
                                "with a fractured mind and moral choices",
                    genres=["psychologique"], themes=["identite", "dilemmes_moraux"], avoid="dragons magic")
    r = rec.recommend(p)
    assert len(r["top"]) == 3
    assert all(0 <= e["score"] <= 1 for e in r["explanations"])
    assert len({e["author"] for e in r["explanations"]}) == 3
    titles = [e["title"] for e in r["explanations"]]
    assert any(t.startswith("Psych") for t in titles)


def test_age_filter(env):
    rec = Recommender("tfidf")
    r = rec.recommend(UserProfile(description="an adventure with animals and friendship", age=9))
    assert all(rec.books.iloc[i]["public"] == "Jeunesse" for i in r["top"])


def test_chatbot_negation(env):
    bot = PreferenceChatbot(Recommender("fasttext"))
    bot.reply("J'aime les dystopies sombres sur la liberté, mais pas de romance")
    assert "sf" in bot.profile.genres and "liberte" in bot.profile.themes
    assert "romance" in bot.profile.avoid and "romance" not in bot.profile.genres


def test_chatbot_soft_negations(env):
    """« rien de trop sombre » ne doit pas ajouter « sombre » ; « pas trop violent » va dans « à éviter » ;
    « se passe » ne déclenche pas le thème mémoire ; « pas trop long » règle la longueur."""
    bot = PreferenceChatbot(Recommender("fasttext"))
    bot.reply("Je veux un polar, rien de trop sombre, et pas trop violent. Ça se passe dans une petite ville.")
    p = bot.profile
    assert "polar_thriller" in p.genres
    assert "sombre" not in p.atmospheres and "memoire" not in p.themes
    assert "violence" in bot.avoid_fr and "graphic violence" in p.avoid
    bot.reply("pas trop long")
    assert p.length == "moyen"


def test_chatbot_assists_questionnaire_result(env):
    """Repris depuis le questionnaire : l'assistant explique, compare, justifie un absent et corrige le profil."""
    rec = Recommender("fasttext")
    prof = UserProfile(description="A psychological story about identity, guilt and a family secret",
                       genres=["psychologique"], themes=["identite"], atmospheres=["sombre"])
    r = rec.recommend(prof)
    bot = PreferenceChatbot(rec, prof, r)
    assert "Je reprends le classement" in bot.greeting()
    assert "obtient" in bot.reply("pourquoi le 2 ?")
    assert "Score global" in bot.reply("compare le 1 et le 3")
    desc = bot.profile.description
    for q in ["de quoi le 1 parle", "le 2 parle de quoi ?", "c'est quoi le 3 ?"]:   # ordre des mots libre
        assert "synopsis est en anglais" in bot.reply(q)
    assert "Je ne suis pas sûr" in bot.reply("il est bien le 1 ?")
    assert bot.profile.description == desc            # une question ne modifie jamais le profil
    other = rec.books["title"].iloc[[i for i in r["ranking"][10:]][0]]
    assert "est classé" in bot.reply(f"pourquoi pas {other} ?")
    bot.reply("enlève sombre")
    assert "sombre" not in bot.profile.atmospheres
    assert prof.atmospheres == ["sombre"]          # le profil du questionnaire n'est pas modifié
    assert bot.reply("moins complexe") and bot.profile.complexity == 2

"""Prétraitement et normalisation du texte (livres et utilisateur)."""
import html
import re
import unicodedata

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

FRENCH_STOP_WORDS = set("""
a à au aux avec ce ces cet cette dans de des du elle elles en et eux il ils je j la le les leur
leurs lui ma mais me même mes moi mon ne nos notre nous on ou où par pas pour qu que qui sa se
ses son sur ta te tes toi ton tu un une vos votre vous y d l n s t c m qu est sont été être avoir
ai as avons avez ont très plus aussi comme si tout tous toutes bien j aime aime aimer
""".split())
STOP_WORDS = set(ENGLISH_STOP_WORDS) | FRENCH_STOP_WORDS

_TAG = re.compile(r"<[^>]+>")
_URL = re.compile(r"https?://\S+|www\.\S+")
_SPACES = re.compile(r"\s+")
_TOKEN = re.compile(r"[a-zà-ÿœæ]+(?:'[a-z]+)?")


def clean_text(text: str) -> str:
    """Nettoyage léger conservant la casse et la ponctuation (entrée SBERT)."""
    if not isinstance(text, str):
        return ""
    text = html.unescape(text)
    text = _TAG.sub(" ", text)
    text = _URL.sub(" ", text)
    text = unicodedata.normalize("NFC", text)
    text = text.replace(" ", " ").replace("’", "'")
    return _SPACES.sub(" ", text).strip()


def normalize(text: str) -> str:
    """Normalisation forte pour les modèles « sac de mots » (TF-IDF, Word2Vec, fastText)."""
    text = clean_text(text).lower()
    return " ".join(tokenize(text))


def tokenize(text: str, remove_stop: bool = True, min_len: int = 2) -> list[str]:
    toks = _TOKEN.findall(text.lower())
    return [t for t in toks if len(t) >= min_len and (not remove_stop or t not in STOP_WORDS)]


def word_count(text: str) -> int:
    return len(clean_text(text).split())


def detect_language(text: str) -> str:
    """Code ISO de la langue ('fr', 'en'...) ; 'unknown' si détection impossible."""
    try:
        from langdetect import DetectorFactory, detect
        DetectorFactory.seed = 0
        return detect(text) if word_count(text) >= 3 else "unknown"
    except Exception:
        return "unknown"


_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"'“])")


def split_sentences(text: str, min_words: int = 5) -> list[str]:
    sents = [s.strip() for s in _SENT.split(clean_text(text))]
    return [s for s in sents if len(s.split()) >= min_words] or [clean_text(text)]

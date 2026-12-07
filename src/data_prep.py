"""Construction du jeu de données de référence (Exigence 2).

Source : « Best Books Ever » (Goodreads), Zenodo record 4265096
         fichier books_1.Best_Books_Ever.csv (~52 000 livres).

Usage :  python -m src.data_prep [--raw chemin.csv] [--max-books 6000]

Sorties : data/processed/books.parquet  (catalogue nettoyé et enrichi)
          data/processed/data_report.md (journal du prétraitement)
"""
import argparse
import ast
import re
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from . import config, labels
from .preprocessing import clean_text, word_count

# ------------------------------------------------------------------ parsing

def parse_list(value) -> list[str]:
    if isinstance(value, list):
        return value
    if not isinstance(value, str) or not value.strip():
        return []
    try:
        out = ast.literal_eval(value)
        return [str(x).strip() for x in out] if isinstance(out, (list, tuple)) else []
    except (ValueError, SyntaxError):
        return [x.strip(" '\"") for x in value.strip("[]").split(",") if x.strip()]


def parse_pages(value) -> float:
    m = re.search(r"\d+", str(value))
    return float(m.group()) if m else np.nan


def parse_year(value) -> float:
    """Année de publication. Le format mm/dd/yy du dataset est ambigu sur le siècle :
    l'année n'est utilisée qu'en dernier recours (voir assign_period)."""
    s = str(value)
    m = re.search(r"\b(1[0-9]{3}|20[0-9]{2})\b", s)
    if m:
        return float(m.group())
    m = re.search(r"\b\d{1,2}/\d{1,2}/(\d{2})\b", s)
    if m:
        yy = int(m.group(1))
        return float(2000 + yy if yy <= 22 else 1900 + yy)
    return np.nan


def clean_author(value: str) -> str:
    first = str(value).split(",")[0]
    return re.sub(r"\s*\(.*?\)", "", first).strip()


def norm_title(t: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(t).lower()).strip()


# ------------------------------------------------------------- enrichissement

def rank_weight(rank: int) -> float:
    """Les genres Goodreads sont triés par nombre de votes : le 1er compte plus."""
    return 1.0 / (1.0 + 0.3 * rank)


def genre_shelf_scores(shelves: list[str]) -> dict[str, float]:
    scores = {}
    for key, g in labels.GENRES.items():
        s = sum(rank_weight(i) for i, sh in enumerate(shelves) if sh in g["shelves"])
        scores[key] = min(1.0, s / 1.5)
    return scores


def assign_public(shelves: list[str]) -> str:
    top = shelves[:6]
    if any(s in labels.ADULT_ONLY_SHELVES for s in shelves):
        return "Adulte"
    if any(s in labels.JUVENILE_SHELVES for s in top):
        return "Jeunesse"
    if any(s in labels.YA_SHELVES for s in top):
        return "Young Adult"
    return "Adulte"


AGE_MIN = {"Jeunesse": 0, "Young Adult": 13, "Adulte": 18}


def assign_period(shelves: list[str], year: float) -> str:
    top = shelves[:10]
    for key in ["antiquite", "moyen_age", "xix", "xx", "futur"]:
        if any(s in labels.PERIOD_SHELVES[key] for s in top):
            return key
    if "Fantasy" in top[:3]:
        return "inconnu"            # monde imaginaire : ni bonus ni malus
    if any(s in labels.PERIOD_SHELVES["contemporain"] for s in top):
        return "contemporain"
    if "Historical Fiction" in top or "Classics" in top:
        return "inconnu"
    if not np.isnan(year) and year >= 1990:
        return "contemporain"
    return "inconnu"


COMPLEX_UP = {"Classics": 1.0, "Literary Fiction": 1.0, "Philosophy": 1.0, "Literature": 0.6,
              "Russian Literature": 1.0, "Magical Realism": 0.8, "Postmodern": 1.0,
              "Poetry": 0.5, "Historical Fiction": 0.3}
COMPLEX_DOWN = {"Childrens": -1.5, "Picture Books": -2.0, "Middle Grade": -1.2,
                "Young Adult": -0.7, "Chick Lit": -0.6, "New Adult": -0.6,
                "Contemporary Romance": -0.5, "Romance": -0.3, "Humor": -0.2}
PACE_UP = {"Thriller": 1.0, "Action": 1.0, "Suspense": 0.8, "Mystery Thriller": 0.8,
           "Adventure": 0.6, "Horror": 0.5, "Crime": 0.5, "Mystery": 0.4}
PACE_DOWN = {"Literary Fiction": -0.8, "Classics": -0.6, "Philosophy": -1.0, "Poetry": -0.8,
             "Magical Realism": -0.4, "Historical Fiction": -0.3}
PACE_WORDS_UP = ["fast-paced", "page-turner", "pulse-pounding", "breathless", "relentless",
                 "action-packed", "race against time", "edge-of-your-seat", "gripping"]
PACE_WORDS_DOWN = ["meditative", "quiet", "contemplative", "lyrical", "slow", "gentle", "elegiac"]


def shelf_signal(shelves: list[str], table: dict) -> float:
    return sum(v * rank_weight(i) for i, s in enumerate(shelves[:10]) for k, v in table.items() if s == k)


def lexical_difficulty(text: str) -> float:
    words = re.findall(r"[A-Za-z]+", text)
    if not words:
        return 0.0
    long_ratio = np.mean([len(w) >= 8 for w in words])
    n_sent = max(1, len(re.findall(r"[.!?]+", text)))
    syll = sum(max(1, len(re.findall(r"[aeiouy]+", w.lower()))) for w in words)
    # Flesch-Kincaid grade level (syllabes estimées par groupes de voyelles)
    grade = 0.39 * len(words) / n_sent + 11.8 * syll / len(words) - 15.59
    return 0.5 * grade / 12 + 0.5 * long_ratio * 4


def to_likert(series: pd.Series) -> pd.Series:
    """Quintiles -> échelle 1 à 5."""
    ranks = series.rank(pct=True, method="average")
    return np.clip(np.ceil(ranks * 5), 1, 5).astype(int)


def zscore(s: pd.Series) -> pd.Series:
    sd = s.std()
    return (s - s.mean()) / sd if sd and sd > 0 else s * 0


def tfidf_keywords(texts: list[str], top_n: int = 8) -> list[list[str]]:
    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=2, max_df=0.4,
                          token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z]+\b", sublinear_tf=True)
    X = vec.fit_transform(texts)
    vocab = np.array(vec.get_feature_names_out())
    out = []
    for i in range(X.shape[0]):
        row = X.getrow(i)
        idx = row.indices[np.argsort(-row.data)][: top_n * 2]
        kws, seen = [], set()
        for w in vocab[idx]:
            if not any(w in s or s in w for s in seen):
                kws.append(w)
                seen.add(w)
            if len(kws) == top_n:
                break
        out.append(kws)
    return out


# ------------------------------------------------------------------ pipeline

def build(raw_path=config.RAW_CSV, max_books=None, out=config.BOOKS_PARQUET) -> pd.DataFrame:
    P = dict(config.PREP)
    if max_books:
        P["max_books"] = max_books
    log = []

    def step(name, d):
        log.append((name, len(d)))
        print(f"{name:<55} {len(d):>7}")

    df = pd.read_csv(raw_path)
    step("Chargement du CSV brut", df)
    df = df.drop(columns=[c for c in P["drop_columns"] if c in df.columns])

    df["description"] = df["description"].map(clean_text)
    df["desc_words"] = df["description"].map(word_count)
    df = df[df["desc_words"] >= P["min_desc_words"]]
    step(f"Description >= {P['min_desc_words']} mots", df)

    if "language" in df.columns and P["languages"]:
        df = df[df["language"].isin(P["languages"])]
        step(f"Langue dans {P['languages']}", df)

    df["shelves"] = df["genres"].map(parse_list)
    df = df[df["shelves"].map(len) > 0]
    step("Au moins un genre Goodreads", df)

    if P["fiction_only"]:
        def is_fiction(sh):
            if "Fiction" in sh[:8]:
                return True
            fiction_shelves = {s for g in labels.GENRES.values() for s in g["shelves"]}
            first = sh[0]
            return first not in labels.NONFICTION_SHELVES and first in fiction_shelves
        df = df[df["shelves"].map(is_fiction)]
        step("Fiction uniquement", df)

    df["author"] = df["author"].map(clean_author)
    df["numRatings"] = pd.to_numeric(df["numRatings"], errors="coerce").fillna(0).astype(int)
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
    df["_t"] = df["title"].map(norm_title) + "|" + df["author"].str.lower()
    df = df.sort_values("numRatings", ascending=False)
    df = df.drop_duplicates("_t").drop_duplicates("description")
    step("Dédoublonnage (titre+auteur, description)", df)

    if P["min_num_ratings"]:
        df = df[df["numRatings"] >= P["min_num_ratings"]]
        step(f"numRatings >= {P['min_num_ratings']}", df)
    if P["max_books"]:
        df = df.head(P["max_books"])
        step(f"Top {P['max_books']} par popularité", df)
    df = df.copy()

    # --- colonnes dérivées
    df["pages"] = df["pages"].map(parse_pages)
    df["pages"] = df["pages"].fillna(df["pages"].median())
    df["year"] = df.get("firstPublishDate", pd.Series(index=df.index)).map(parse_year)
    df["year"] = df["year"].fillna(df["publishDate"].map(parse_year) if "publishDate" in df else np.nan)
    df["setting_list"] = df["setting"].map(parse_list) if "setting" in df else [[]] * len(df)

    gscores = df["shelves"].map(genre_shelf_scores)
    for key in labels.GENRES:
        df[f"g_{key}"] = gscores.map(lambda d, k=key: d[k])
    gcols = [f"g_{k}" for k in labels.GENRES]
    df["genres_macro"] = df[gcols].apply(
        lambda r: [c[2:] for c in r.sort_values(ascending=False).index if r[c] >= 0.25][:3], axis=1)
    df["genre_main"] = df["genres_macro"].map(lambda g: g[0] if g else "contemporain")

    df["public"] = df["shelves"].map(assign_public)
    df["age_min"] = df["public"].map(AGE_MIN)
    df["period"] = [assign_period(s, y) for s, y in zip(df["shelves"], df["year"])]

    page_pct = df["pages"].rank(pct=True)
    lex = df["description"].map(lexical_difficulty)
    df["complexity_raw"] = (1.2 * page_pct + 0.6 * zscore(lex)
                            + df["shelves"].map(lambda s: shelf_signal(s, COMPLEX_UP) + shelf_signal(s, COMPLEX_DOWN)))
    df["complexity"] = to_likert(df["complexity_raw"])

    low = df["description"].str.lower()
    words = low.map(lambda t: sum(w in t for w in PACE_WORDS_UP) - sum(w in t for w in PACE_WORDS_DOWN))
    df["pace_raw"] = (df["shelves"].map(lambda s: shelf_signal(s, PACE_UP) + shelf_signal(s, PACE_DOWN))
                      + 0.4 * words - 0.5 * page_pct)
    df["pace"] = to_likert(df["pace_raw"])

    df["keywords"] = tfidf_keywords(df["description"].tolist())

    df = df.drop(columns=["_t"]).reset_index(drop=True)
    df.insert(0, "book_id", np.arange(len(df)))
    keep = ["book_id", "bookId", "title", "series", "author", "rating", "numRatings", "description",
            "desc_words", "language", "shelves", "genres_macro", "genre_main", *gcols, "public", "age_min",
            "period", "year", "pages", "complexity", "complexity_raw", "pace", "pace_raw",
            "keywords", "setting_list", "awards", "likedPercent", "publisher", "coverImg"]
    df = df[[c for c in keep if c in df.columns]]
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    write_report(df, log, out.parent / "data_report.md")
    print(f"\n-> {out} ({len(df)} livres)")
    return df


def write_report(df, log, path):
    lines = ["# Rapport de préparation des données", "",
             "Source : Best Books Ever (Goodreads), Zenodo 4265096.", "",
             "## Étapes de filtrage", "", "| Étape | Livres |", "|---|---|"]
    lines += [f"| {n} | {c} |" for n, c in log]
    lines += ["", "## Genre principal (reclassé)", "", "| Genre | Livres |", "|---|---|"]
    for g, c in df["genre_main"].value_counts().items():
        lines.append(f"| {labels.fr(labels.GENRES, g)} | {c} |")
    lines += ["", "## Public", "", "| Public | Livres |", "|---|---|"]
    lines += [f"| {p} | {c} |" for p, c in df["public"].value_counts().items()]
    lines += ["", "## Période", "", "| Période | Livres |", "|---|---|"]
    lines += [f"| {labels.PERIODS.get(p, p)} | {c} |" for p, c in df["period"].value_counts().items()]
    top = Counter(s for sh in df["shelves"] for s in sh[:5]).most_common(25)
    lines += ["", "## Étagères Goodreads les plus fréquentes (top 5 de chaque livre)", ""]
    lines += [", ".join(f"{s} ({c})" for s, c in top)]
    lines += ["", "## Longueur des descriptions (mots)", "",
              df["desc_words"].describe().round(1).to_string()]
    path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=str(config.RAW_CSV))
    ap.add_argument("--max-books", type=int, default=None)
    a = ap.parse_args()
    build(a.raw, a.max_books)

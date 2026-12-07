"""Chemins, paramètres de préparation et poids par défaut du moteur."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
ARTIFACTS = ROOT / "artifacts"
RESULTS = ROOT / "results"
EVAL_DIR = ROOT / "eval"

RAW_CSV = DATA_RAW / "books_1.Best_Books_Ever.csv"   # fichier Zenodo 4265096
BOOKS_PARQUET = DATA_PROCESSED / "books.parquet"

# ---------------------------------------------------------------- préparation
PREP = {
    "languages": ["English"],      # langue des descriptions conservées
    "min_desc_words": 30,          # descriptions trop courtes = peu informatives
    "min_num_ratings": 0,          # 0 = pas de seuil de popularité
    "max_books": None,             # None = tout le catalogue filtré (sinon top N par numRatings)
    "fiction_only": True,          # garder la fiction en priorité
    "drop_columns": ["edition"],    # coverImg est conservé pour afficher les couvertures
}

# ---------------------------------------------------------------- modèles
SBERT_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
BACKENDS = ["tfidf", "word2vec", "fasttext", "sbert"]
DEFAULT_BACKEND = "sbert"

# ---------------------------------------------------------------- scoring
# Poids par défaut ; themes / atmosphere / style sont remplacés par les
# réponses Likert (1-5) de l'utilisateur.
DEFAULT_WEIGHTS = {
    "description": 3.0,   # w1 texte libre vs synopsis
    "themes": 3.0,        # w2 (Likert importance thèmes)
    "atmosphere": 3.0,    # w3 (Likert importance atmosphère)
    "style": 2.0,         # w4 (Likert importance style)
    "genre": 2.0,         # w5 affinité de genre
    "avoid": 0.6,         # w6 pénalité « à éviter »
    "liked_book": 3.0,    # w7 proximité avec le livre aimé
    "complexity": 1.0,    # w8 proximité de complexité
    "pace": 1.0,          # w9 proximité de rythme
}

THRESHOLDS = {
    "avoid_tau": 0.55,         # seuil au-delà duquel la pénalité s'applique
    "label_match": 0.60,       # score normalisé pour dire « le livre traite de X »
    "min_display_score": 0.35, # en dessous : correspondance jugée faible
    "period_malus": 0.05,      # filtre souple période
    "length_malus": 0.05,      # filtre souple longueur
}

# similarité entre le livre aimé et chaque livre : le synopsis seul ne suffit pas (celui de Gone Girl parle
# surtout d'un mariage, ses plus proches voisins étaient des romances). On combine trois vues du livre.
LIKED_BOOK_MIX = {
    "synopsis": 0.50,   # cosinus des embeddings de synopsis
    "labels": 0.25,     # cosinus des profils zero-shot (thèmes, atmosphères, styles)
    "genre": 0.25,      # cosinus des profils de genre (étagères + zero-shot)
}

TOP_K = 3
ONE_BOOK_PER_AUTHOR = True     # diversité du top 3

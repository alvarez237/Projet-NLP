"""Pré-calcul des embeddings et des scores zero-shot du catalogue.

Usage :  python -m src.indexing --backend sbert      (ou tfidf, word2vec, fasttext, all)

Pour chaque backend, écrit dans artifacts/<backend>/ :
- desc.npy / desc.npz       embeddings des synopsis
- sent_*                    embeddings des phrases (explications)
- labels.npz                similarités synopsis x (thèmes, atmosphères, styles, genres)
- map.npz + reducer.pkl     projection 2D (UMAP, sinon PCA) et clusters KMeans
Le backend par défaut (sbert) réécrit aussi les colonnes Themes / Style / Atmosphere
du catalogue (classification zero-shot par similarité).
"""
import argparse
import pickle

import numpy as np
import pandas as pd
from scipy import sparse

from . import config, labels
from .backends import cosine, make_backend
from .preprocessing import split_sentences


def label_texts(table):
    return list(table.keys()), [labels.en(table, k) for k in table]


def save_matrix(path_noext, X):
    if sparse.issparse(X):
        sparse.save_npz(f"{path_noext}.npz", X.tocsr())
    else:
        np.save(f"{path_noext}.npy", X.astype(np.float32))


def load_matrix(path_noext):
    from pathlib import Path
    p = Path(f"{path_noext}.npz")
    if p.exists():
        return sparse.load_npz(p).tocsr()
    return np.load(f"{path_noext}.npy")


def pct_rank(S: np.ndarray) -> np.ndarray:
    """Rang centile par colonne : position du livre parmi le catalogue pour un libellé."""
    return pd.DataFrame(S).rank(pct=True).to_numpy(dtype=np.float32)


def project_2d(E, n_clusters=12, seed=42):
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA, TruncatedSVD
    pre = None
    if sparse.issparse(E):
        pre = TruncatedSVD(n_components=min(100, E.shape[1] - 1), random_state=seed).fit(E)
        X = pre.transform(E)
    else:
        X = E
    try:
        import umap
        reducer = umap.UMAP(n_neighbors=min(15, len(X) - 1), min_dist=0.1, metric="cosine",
                            random_state=seed).fit(X)
        coords = reducer.embedding_
    except Exception:
        reducer = PCA(n_components=2, random_state=seed).fit(X)
        coords = reducer.transform(X)
    k = min(n_clusters, max(2, len(X) // 10))
    clusters = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(X)
    return coords.astype(np.float32), clusters, (pre, reducer)


def build(backend_name: str, books: pd.DataFrame | None = None, write_catalog=None):
    books = books if books is not None else pd.read_parquet(config.BOOKS_PARQUET)
    out = config.ARTIFACTS / backend_name
    out.mkdir(parents=True, exist_ok=True)
    print(f"[{backend_name}] {len(books)} livres")

    be = make_backend(backend_name).fit(books["description"].tolist())
    be.save(out)
    E = be.encode(books["description"].tolist()) if backend_name != "sbert" else \
        be.encode(books["description"].tolist(), show_progress=True)
    save_matrix(out / "desc", E)

    # phrases des synopsis (pour citer la phrase la plus proche dans l'explication)
    sents, owner = [], []
    for i, d in enumerate(books["description"]):
        for s in split_sentences(d):
            sents.append(s)
            owner.append(i)
    save_matrix(out / "sent", be.encode(sents))
    pd.DataFrame({"book_idx": owner, "sentence": sents}).to_parquet(out / "sentences.parquet")

    # zero-shot : similarité synopsis x libellés
    blobs = {}
    for name, table in [("themes", labels.THEMES), ("atmospheres", labels.ATMOSPHERES),
                        ("styles", labels.STYLES), ("genres", labels.GENRES)]:
        keys, texts = label_texts(table)
        L = be.encode(texts)
        blobs[f"{name}_raw"] = cosine(E, L).astype(np.float32)
        blobs[f"{name}_keys"] = np.array(keys)
        if name == "genres":   # affinité entre genres (Exigence : relations entre catégories)
            blobs["genre_affinity"] = cosine(L, L).astype(np.float32)
    np.savez(out / "labels.npz", **blobs)

    coords, clusters, reducers = project_2d(E)
    np.savez(out / "map.npz", coords=coords, clusters=clusters)
    with open(out / "reducer.pkl", "wb") as f:
        pickle.dump(reducers, f)

    if write_catalog if write_catalog is not None else backend_name == config.DEFAULT_BACKEND:
        enrich_catalog(books, blobs)
    print(f"[{backend_name}] artefacts -> {out}")


def top_labels(raw, keys, table, n):
    P = pct_rank(raw)
    idx = np.argsort(-P, axis=1)[:, :n]
    return [[labels.fr(table, keys[j]) for j in row] for row in idx]


def enrich_catalog(books, blobs):
    """Colonnes lisibles Themes / Atmosphere / Style (structure demandée par le sujet)."""
    books = books.copy()
    books["themes"] = top_labels(blobs["themes_raw"], blobs["themes_keys"], labels.THEMES, 3)
    books["atmosphere"] = top_labels(blobs["atmospheres_raw"], blobs["atmospheres_keys"], labels.ATMOSPHERES, 2)
    books["style"] = top_labels(blobs["styles_raw"], blobs["styles_keys"], labels.STYLES, 2)
    books.to_parquet(config.BOOKS_PARQUET, index=False)
    export = books[["book_id", "genre_main", "title", "author", "description", "themes", "style",
                    "keywords", "atmosphere", "public", "period", "complexity", "pace", "pages"]].copy()
    export["genre_main"] = export["genre_main"].map(lambda g: labels.fr(labels.GENRES, g))
    for c in ["themes", "style", "keywords", "atmosphere"]:
        export[c] = export[c].map(lambda x: ", ".join(x))
    export.columns = ["BookID", "Genre", "Title", "Author", "Synopsis", "Themes", "Style", "Keywords",
                      "Atmosphere", "Public", "Period", "Complexity", "Pace", "Pages"]
    export.to_csv(config.DATA_PROCESSED / "books_reference.csv", index=False)
    print(f"catalogue enrichi -> {config.DATA_PROCESSED / 'books_reference.csv'}")


def keybert_keywords(top_n=8):
    """Optionnel : remplace les mots-clés TF-IDF par KeyBERT (nécessite keybert + sbert)."""
    from keybert import KeyBERT
    from .backends import SbertBackend
    books = pd.read_parquet(config.BOOKS_PARQUET)
    kw = KeyBERT(model=SbertBackend().model)
    res = kw.extract_keywords(books["description"].tolist(), keyphrase_ngram_range=(1, 2),
                              stop_words="english", use_mmr=True, diversity=0.5, top_n=top_n)
    books["keywords"] = [[k for k, _ in r] for r in res]
    books.to_parquet(config.BOOKS_PARQUET, index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default=config.DEFAULT_BACKEND, choices=config.BACKENDS + ["all"])
    ap.add_argument("--keybert", action="store_true")
    a = ap.parse_args()
    if a.keybert:
        keybert_keywords()
    names = config.BACKENDS if a.backend == "all" else [a.backend]
    for n in names:
        build(n)

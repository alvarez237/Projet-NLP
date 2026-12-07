"""Représentations vectorielles comparées (Exigence 3).

Toutes exposent la même interface : fit(corpus) puis encode(textes) -> vecteurs
normalisés L2, de sorte que la similarité cosinus se réduit à un produit scalaire.

- tfidf    : baseline « mots-clés » (sac de mots pondéré, creux)
- word2vec : embeddings statiques entraînés sur les synopsis (moyenne pondérée SIF)
- fasttext : idem avec sous-mots (gère mieux les mots rares / mal orthographiés)
- sbert    : embeddings contextuels de phrases, modèle multilingue pré-entraîné
"""
from __future__ import annotations

import pickle
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import sparse

from .config import SBERT_MODEL
from .preprocessing import clean_text, normalize, tokenize


def l2_normalize(X):
    if sparse.issparse(X):
        from sklearn.preprocessing import normalize as sk_norm
        return sk_norm(X)
    n = np.linalg.norm(X, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return X / n


def cosine(A, B) -> np.ndarray:
    """Matrice de similarité cosinus entre lignes déjà normalisées."""
    S = A @ B.T
    return S.toarray() if sparse.issparse(S) else np.asarray(S)


class Backend:
    name = "base"
    multilingual = False

    def fit(self, corpus: list[str]) -> "Backend":
        return self

    def encode(self, texts: list[str]):
        raise NotImplementedError

    def save(self, d: Path):
        d.mkdir(parents=True, exist_ok=True)
        with open(d / f"{self.name}_model.pkl", "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(name: str, d: Path) -> "Backend":
        if name == "sbert":
            return SbertBackend()
        with open(d / f"{name}_model.pkl", "rb") as f:
            return pickle.load(f)


class TfidfBackend(Backend):
    name = "tfidf"

    def fit(self, corpus):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.vec = TfidfVectorizer(preprocessor=normalize, ngram_range=(1, 2), min_df=2,
                                   max_df=0.5, sublinear_tf=True)
        self.vec.fit(corpus)
        return self

    def encode(self, texts):
        return l2_normalize(self.vec.transform(texts).tocsr())


class _StaticEmbeddings(Backend):
    """Moyenne pondérée (Smooth Inverse Frequency, Arora et al. 2017) des vecteurs de mots."""
    dim = 200
    sif_a = 1e-3

    def _model(self, sentences):
        raise NotImplementedError

    def fit(self, corpus):
        sentences = [tokenize(clean_text(t)) for t in corpus]
        counts = Counter(w for s in sentences for w in s)
        total = sum(counts.values())
        self.freq = {w: c / total for w, c in counts.items()}
        self.model = self._model(sentences)
        return self

    def _vec(self, word):
        kv = self.model.wv
        if word in kv.key_to_index:
            return kv[word]
        if self.name == "fasttext":          # vecteur reconstruit par n-grammes de caractères
            return kv[word]
        return None

    def encode(self, texts):
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            vs, ws = [], []
            for w in tokenize(clean_text(t)):
                v = self._vec(w)
                if v is not None:
                    vs.append(v)
                    ws.append(self.sif_a / (self.sif_a + self.freq.get(w, 0.0)))
            if vs:
                out[i] = np.average(np.vstack(vs), axis=0, weights=ws)
        return l2_normalize(out)


class Word2VecBackend(_StaticEmbeddings):
    name = "word2vec"

    def _model(self, sentences):
        from gensim.models import Word2Vec
        return Word2Vec(sentences, vector_size=self.dim, window=6, min_count=3, sg=1,
                        epochs=15, workers=4, seed=42)


class FastTextBackend(_StaticEmbeddings):
    name = "fasttext"

    def _model(self, sentences):
        from gensim.models import FastText
        return FastText(sentences, vector_size=self.dim, window=6, min_count=3, sg=1,
                        epochs=15, workers=4, seed=42, min_n=3, max_n=5)


class SbertBackend(Backend):
    name = "sbert"
    multilingual = True
    _cache = {}

    def __init__(self, model_name: str = SBERT_MODEL):
        self.model_name = model_name

    @property
    def model(self):
        if self.model_name not in self._cache:
            from sentence_transformers import SentenceTransformer
            self._cache[self.model_name] = SentenceTransformer(self.model_name)
        return self._cache[self.model_name]

    def encode(self, texts, batch_size=64, show_progress=False):
        return self.model.encode([clean_text(t) for t in texts], batch_size=batch_size,
                                 normalize_embeddings=True, show_progress_bar=show_progress,
                                 convert_to_numpy=True).astype(np.float32)

    def save(self, d: Path):
        d.mkdir(parents=True, exist_ok=True)   # rien à sauvegarder : modèle pré-entraîné


BACKEND_CLASSES = {"tfidf": TfidfBackend, "word2vec": Word2VecBackend,
                   "fasttext": FastTextBackend, "sbert": SbertBackend}


def make_backend(name: str) -> Backend:
    return BACKEND_CLASSES[name]()

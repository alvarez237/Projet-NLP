"""Évaluation : comparaison des modèles et réglage des poids (justifie le choix du modèle, Exigence 3).

Vérité terrain « silver » : un livre est pertinent pour un profil test s'il porte
les étagères Goodreads indiquées (votes de lecteurs, indépendants du synopsis).

Trois modes :
- text        : description libre seule (compare les modèles d'embeddings à armes égales) ;
- full        : questionnaire complet, tel que l'application le calcule ;
- full_noshelf: questionnaire complet sans aucune information issue des étagères (genre et style par
                zero-shot seulement, sans complexité, rythme ni période, eux aussi dérivés des étagères).
                C'est le mode non circulaire : le moteur n'y voit pas les étiquettes qui servent à le juger.

Usage :
    python -m src.evaluation compare      # TF-IDF vs Word2Vec vs fastText vs SBERT
    python -m src.evaluation tune         # itérations de poids / seuils (backend sbert)
    python -m src.evaluation tune --backend fasttext

Sorties : results/eval_backends.csv, results/eval_backends.md, results/iterations.csv
"""
import argparse
import json
from datetime import datetime

import numpy as np
import pandas as pd

from . import config
from .engine import Recommender, UserProfile

K = 3
MODES = ["text", "full", "full_noshelf"]
MODE_FR = {"text": "texte seul", "full": "questionnaire complet", "full_noshelf": "questionnaire sans étagères"}


def load_profiles():
    return json.loads((config.EVAL_DIR / "profiles.json").read_text(encoding="utf-8"))


def is_relevant(shelves, rule) -> bool:
    s = set(list(shelves)[:10])
    if "all" in rule and not set(rule["all"]) <= s:
        return False
    if "any" in rule and not (set(rule["any"]) & s):
        return False
    if "none" in rule and set(rule["none"]) & s:
        return False
    return True


def metrics(rel: list[int], n_relevant: int, k=K) -> dict:
    rel = np.asarray(rel, dtype=float)
    p_k = rel[:k].mean()
    dcg = sum(r / np.log2(i + 2) for i, r in enumerate(rel[:k]))
    idcg = sum(1 / np.log2(i + 2) for i in range(min(k, n_relevant)))
    first = np.argmax(rel > 0) if rel.any() else None
    return {"P@3": p_k, "nDCG@3": dcg / idcg if idcg else 0.0, "P@10": rel[:10].mean(),
            "MRR": 1 / (first + 1) if first is not None else 0.0}


def make_profile(p, lang="fr", mode="full", rec=None):
    prof = UserProfile(description=p[lang])
    if mode in ("full", "full_noshelf"):
        for k, v in p["profile"].items():
            setattr(prof, k, v)
    if mode == "full_noshelf":
        # complexité, rythme et période sont estimés en partie à partir des étagères : neutralisés
        prof.complexity, prof.pace, prof.period = 3, 3, "indifferent"
    elif "age" in p["profile"]:
        prof.age = p["profile"]["age"]          # le filtre d'âge reste une contrainte dure
    return prof


def evaluate(rec: Recommender, profiles, lang="fr", mode="full") -> pd.DataFrame:
    rows = []
    shelves = rec.books["shelves"]
    for p in profiles:
        prof = make_profile(p, lang, mode)
        r = rec.recommend(prof, k=10, explain=False)
        ranked = r["top"]                       # top 10 avec diversité d'auteurs
        rel = [int(is_relevant(shelves.iloc[i], p["relevant"])) for i in ranked]
        cand = r["mask"]
        n_rel = int(sum(is_relevant(s, p["relevant"]) for s, m in zip(shelves, cand) if m))
        rows.append({"profile": p["id"], "name": p["name"], "n_relevant": n_rel,
                     **metrics(rel, n_rel), "top3": " | ".join(rec.books["title"].iloc[ranked[:3]])})
    return pd.DataFrame(rows)


def compare(backends=None):
    profiles = load_profiles()
    backends = backends or [b for b in config.BACKENDS if (config.ARTIFACTS / b / "labels.npz").exists()]
    summary, details = [], []
    for b in backends:
        rec = Recommender(b)
        rec_ns = rec.without_shelves()
        for mode in MODES:
            for lang in ["fr", "en"]:
                df = evaluate(rec_ns if mode == "full_noshelf" else rec, profiles, lang, mode)
                df.insert(0, "backend", b)
                df.insert(1, "mode", mode)
                df.insert(2, "lang", lang)
                details.append(df)
                summary.append({"backend": b, "mode": mode, "lang": lang,
                                **df[["P@3", "nDCG@3", "P@10", "MRR"]].mean().round(3).to_dict()})
                print(summary[-1])
    config.RESULTS.mkdir(exist_ok=True)
    pd.concat(details).to_csv(config.RESULTS / "eval_details.csv", index=False)
    s = pd.DataFrame(summary)
    s.to_csv(config.RESULTS / "eval_backends.csv", index=False)
    md = ["# Comparaison des modèles", "",
          f"{len(profiles)} profils tests, vérité terrain = étagères Goodreads.",
          "mode text = description libre seule ; full = questionnaire complet ; "
          "full_noshelf = questionnaire complet sans aucune donnée issue des étagères (non circulaire).", "",
          s.to_markdown(index=False)]
    (config.RESULTS / "eval_backends.md").write_text("\n".join(md), encoding="utf-8")
    return s


# Itérations de réglage : chaque configuration est évaluée et consignée.
ITERATIONS = [
    ("v0 poids égaux", {k: 1.0 for k in config.DEFAULT_WEIGHTS} | {"avoid": 0.6}, {}),
    ("v1 défaut", {}, {}),
    ("v2 description dominante", {"description": 5.0}, {}),
    ("v3 genre renforcé", {"genre": 4.0}, {}),
    ("v4 sans complexité/rythme", {"complexity": 0.0, "pace": 0.0}, {}),
    ("v5 filtres souples forts", {}, {"period_malus": 0.15, "length_malus": 0.15}),
    ("v6 pénalité forte", {"avoid": 1.0}, {"avoid_tau": 0.45}),
]


def tune(backend=config.DEFAULT_BACKEND, lang="fr"):
    profiles = load_profiles()
    rows = []
    for name, w, th in ITERATIONS:
        rec = Recommender(backend, weights=w, thresholds=th)
        df = evaluate(rec, profiles, lang, "full")
        m = df[["P@3", "nDCG@3", "P@10", "MRR"]].mean().round(3).to_dict()
        rows.append({"date": datetime.now().strftime("%Y-%m-%d %H:%M"), "backend": backend,
                     "iteration": name, "weights": json.dumps(w), "thresholds": json.dumps(th), **m})
        print(rows[-1])
    out = config.RESULTS / "iterations.csv"
    df = pd.DataFrame(rows)
    df.to_csv(out, mode="a", header=not out.exists(), index=False)
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["compare", "tune"])
    ap.add_argument("--backend", default=config.DEFAULT_BACKEND)
    a = ap.parse_args()
    compare() if a.cmd == "compare" else tune(a.backend)

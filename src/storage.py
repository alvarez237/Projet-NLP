"""Stockage structuré des réponses au questionnaire (sujet, p. 4 : « collecter et stocker les réponses
dans un format structuré »).

Chaque recherche (questionnaire, saisie rapide de l'accueil ou chatbot) ajoute :
- une ligne JSON complète dans data/responses/responses.jsonl (profil + top 3 + scores par critère) ;
- une ligne à plat dans data/responses/responses.csv, lisible directement dans Excel ou pandas.

Le JSONL garde la structure (listes, dictionnaires) ; le CSV sert aux analyses rapides.
"""
import csv
import json
import uuid
from datetime import datetime
from pathlib import Path

from . import config
from .engine import CRITERIA_FR, UserProfile

RESPONSES_DIR = config.ROOT / "data" / "responses"
JSONL = RESPONSES_DIR / "responses.jsonl"
CSV = RESPONSES_DIR / "responses.csv"

CSV_FIELDS = ["id", "date", "source", "backend", "description", "genres", "themes", "themes_other",
              "atmospheres", "styles", "period", "length", "age", "complexity", "pace", "imp_themes",
              "imp_style", "imp_atmosphere", "liked_book", "avoid", "avoid_quick", "guided",
              "top1", "score1", "top2", "score2", "top3", "score3"]


def build_record(profile: UserProfile, result: dict, rec, source: str, guided: dict | None = None) -> dict:
    """Assemble la réponse : ce que l'utilisateur a saisi et ce que le moteur en a tiré."""
    books = rec.books
    liked = None
    if profile.liked_book is not None:
        m = books["book_id"] == profile.liked_book
        liked = books.loc[m, "title"].iloc[0] if m.any() else profile.liked_book
    top = []
    for i in result.get("top", []):
        top.append({"title": books.at[i, "title"], "author": books.at[i, "author"],
                    "score": round(float(result["total"][i]), 4),
                    # score de chaque critère (bloc) pour ce livre : la « couverture » détaillée
                    "criteria": {CRITERIA_FR.get(k, k): round(float(v[i]), 4)
                                 for k, v in result["contrib"].items()}})
    return {"id": uuid.uuid4().hex[:12], "date": datetime.now().isoformat(timespec="seconds"),
            "source": source, "backend": rec.backend_name,
            "profile": {**profile.to_dict(), "liked_book": liked},
            "guided": guided or {}, "weights": {CRITERIA_FR.get(k, k): float(w) for k, w in result["weights"].items()},
            "top": top}


def _flat(record: dict) -> dict:
    """Version à plat pour le CSV : listes jointes par « ; »."""
    p = record["profile"]
    row = {"id": record["id"], "date": record["date"], "source": record["source"], "backend": record["backend"],
           "guided": "; ".join(f"{k}={v}" for k, v in record["guided"].items())}
    for k in CSV_FIELDS:
        if k in p:
            v = p[k]
            row[k] = "; ".join(map(str, v)) if isinstance(v, list) else ("" if v is None else v)
    for n, b in enumerate(record["top"][:3], start=1):
        row[f"top{n}"] = f"{b['title']} ({b['author']})"
        row[f"score{n}"] = b["score"]
    return row


def save_response(profile: UserProfile, result: dict, rec, source: str, guided: dict | None = None,
                  folder: Path | None = None) -> dict:
    """Ajoute la réponse aux deux fichiers et la renvoie."""
    folder = folder or RESPONSES_DIR
    folder.mkdir(parents=True, exist_ok=True)
    record = build_record(profile, result, rec, source, guided)
    with open(folder / JSONL.name, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    path = folder / CSV.name
    new = not path.exists()
    # utf-8-sig : Excel reconnaît les accents à l'ouverture
    with open(path, "a", encoding="utf-8-sig" if new else "utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(_flat(record))
    return record


def load_responses(folder: Path | None = None) -> list[dict]:
    """Relit toutes les réponses enregistrées (pour analyse ou démonstration)."""
    path = (folder or RESPONSES_DIR) / JSONL.name
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

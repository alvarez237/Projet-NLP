"""Stockage structuré des réponses : une ligne JSONL et une ligne CSV par recherche."""
import csv
from types import SimpleNamespace

import numpy as np
import pandas as pd

from src.engine import UserProfile
from src.storage import load_responses, save_response


def test_save_response_jsonl_and_csv(tmp_path):
    books = pd.DataFrame({"book_id": [10, 11, 12, 13], "title": ["A", "B", "C", "D"],
                          "author": ["x", "y", "z", "w"]})
    rec = SimpleNamespace(books=books, backend_name="sbert")
    result = {"top": [2, 0, 1], "total": np.array([0.8, 0.7, 0.9, 0.1]),
              "weights": {"description": 3.0, "themes": 4.0},
              "contrib": {"description": np.array([.3, .2, .4, 0]), "themes": np.array([.5, .5, .5, .1])}}
    prof = UserProfile(description="une enquête lente à la montagne", themes=["identite"], liked_book=13)

    save_response(prof, result, rec, "questionnaire", guided={"livre_marquant": "Oui"}, folder=tmp_path)
    save_response(prof, result, rec, "chatbot", folder=tmp_path)

    rows = load_responses(tmp_path)
    assert [r["source"] for r in rows] == ["questionnaire", "chatbot"]
    assert rows[0]["profile"]["liked_book"] == "D"          # id converti en titre
    assert rows[0]["top"][0]["title"] == "C" and rows[0]["top"][0]["score"] == 0.9
    assert set(rows[0]["top"][0]["criteria"]) == {"Description libre", "Thèmes"}

    with open(tmp_path / "responses.csv", encoding="utf-8-sig") as f:
        table = list(csv.DictReader(f))
    assert len(table) == 2 and table[0]["themes"] == "identite" and table[0]["top1"] == "C (z)"
    assert table[0]["guided"] == "livre_marquant=Oui"

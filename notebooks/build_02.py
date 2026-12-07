"""Construit et exécute notebooks/02_analyse_semantique.ipynb (python notebooks/build_02.py)."""
import sys
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "02_analyse_semantique.ipynb"
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# 02 — Analyse sémantique, scoring et recommandation, pas à pas

Ce notebook documente le cœur du projet en l'exécutant sur des exemples concrets. Il suit les exigences du sujet :

| Section | Exigence du sujet |
|---|---|
| 1. Le jeu de données de référence | Exigence 2 |
| 2. Prétraitement | Exigence 3 |
| 3. Embeddings et similarité cosinus | Exigence 3 |
| 4. Sémantique contre mots-clés : pourquoi SBERT | Exigence 3 (justification du modèle) |
| 5. Zero-shot : thèmes, atmosphère, style, genre | Exigence 2 (catégories) et 3 |
| 6. Le score, critère par critère | Exigence 4 |
| 7. Score de couverture par bloc et par genre | Résultats attendus, Exigence 6 |
| 8. Top 3 et explications | Exigence 5 |
| 9. Comparaison des quatre modèles | Exigence 3 |
| 10. Difficulté rencontrée : la normalisation | Présentation |
| 11. Stockage structuré des réponses | Interface (p. 4 du sujet) |

Prérequis : `python -m src.data_prep` puis `python -m src.indexing` (voir le README), qui produisent
`data/processed/books.parquet` et les index dans `artifacts/`.
""")

code("""
# le notebook se lance depuis notebooks/ : on remonte à la racine du projet pour importer src/
import os, sys, json
from pathlib import Path
if Path.cwd().name == "notebooks":
    os.chdir("..")
sys.path.insert(0, str(Path.cwd()))

import numpy as np
import pandas as pd
pd.set_option("display.max_colwidth", 90)

from src import config, labels
from src.backends import Backend, cosine
from src.engine import CRITERIA_FR, Recommender, UserProfile
from src.preprocessing import clean_text, detect_language, normalize
""")

md("""
## 1. Le jeu de données de référence

Source : *Goodreads Best Books Ever* (Zenodo 4265096). Après nettoyage (`src/data_prep.py`) : synopsis
d'au moins 30 mots, doublons titre + auteur supprimés, genres Goodreads regroupés en 12 macro-genres.
Chaque livre est une ligne avec du texte (synopsis), des catégories (genres, public, période) et des attributs
(complexité et rythme estimés de 1 à 5, pages, mots-clés).

On charge le moteur avec le modèle SBERT multilingue (`paraphrase-multilingual-MiniLM-L12-v2`).
""")

code("""
rec = Recommender("sbert")
b = rec.books
print(f"{len(b):,} livres".replace(",", " "))
b[["title", "author", "genre_main", "public", "period", "complexity", "pace", "pages", "desc_words"]].head(5)
""")

code("""
# répartition des catégories de référence
pd.DataFrame({"livres": b["genre_main"].value_counts(),
              "genre (FR)": [labels.fr(labels.GENRES, g) for g in b["genre_main"].value_counts().index]})
""")

md("""
## 2. Prétraitement

Le texte de l'utilisateur est nettoyé (`clean_text`) et sa langue détectée. SBERT est multilingue et reçoit le
texte tel quel : la ponctuation et les mots vides portent du sens pour un modèle contextuel. TF-IDF, Word2Vec et
fastText, entraînés sur les synopsis anglais, reçoivent une version normalisée (minuscules, lemmes, sans mots vides).

Sur une phrase française, cette normalisation pensée pour l'anglais est mal adaptée : on voit ci-dessous
« l'identité » devenir « l'identit », et la plupart des mots restent inconnus du vocabulaire anglais. C'est une
des raisons des mauvais scores de ces modèles en français (section 9), et un argument de plus pour SBERT multilingue.
""")

code("""
texte = ("J'aime les romans psychologiques qui explorent l'identité, les relations personnelles et les "
         "dilemmes moraux, en particulier les histoires avec des personnages complexes.")
print("langue détectée :", detect_language(texte))
print("nettoyé         :", clean_text(texte))
print("normalisé       :", normalize(texte))
""")

md("""
## 3. Embeddings et similarité cosinus

Le texte devient un vecteur de 384 dimensions. Chaque synopsis du catalogue a été encodé de la même façon
lors de l'indexation (matrice `rec.E`). La similarité cosinus entre le vecteur de l'utilisateur et chaque
synopsis donne un score de proximité de sens.

L'exemple est celui du sujet (Thème 3), écrit en français alors que les synopsis sont en anglais.
""")

code("""
v = rec.encode(texte)
print("dimension de l'embedding :", v.shape)
sims = cosine(v, rec.E)[0]                     # un cosinus par livre du catalogue
best = np.argsort(-sims)[:5]
pd.DataFrame({"titre": b["title"].iloc[best].values, "auteur": b["author"].iloc[best].values,
              "cosinus": sims[best].round(3),
              "début du synopsis": b["description"].iloc[best].str[:90].values})
""")

code("""
# distribution des cosinus : les valeurs brutes sont serrées, d'où la normalisation de la section 6
pd.Series(sims).describe(percentiles=[.5, .9, .99]).round(3)
""")

md("""
## 4. Sémantique contre mots-clés : pourquoi SBERT

On compare les quatre modèles sur trois paires de phrases :

- **traduction** : même sens, langues différentes ;
- **paraphrase** : même sens, aucun mot en commun ;
- **contrôle** : sens différent.

Un bon modèle sémantique doit donner un cosinus élevé aux deux premières paires et bas à la troisième.
""")

code("""
paires = {
    "traduction": ("Un enquêteur traque un tueur en série dans une ville enneigée.",
                   "A detective hunts a serial killer in a snowy town."),
    "paraphrase": ("Two young lovers from rival families are kept apart.",
                   "A forbidden romance between the children of enemy clans."),
    "contrôle":   ("Two young lovers from rival families are kept apart.",
                   "A spaceship crew explores a distant planet."),
}
modeles = {n: Backend.load(n, config.ARTIFACTS / n) for n in ["tfidf", "word2vec", "fasttext", "sbert"]
           if (config.ARTIFACTS / n).exists()}

def cos_paire(be, a, c):
    # les modèles non multilingues reçoivent le texte normalisé, comme dans le moteur
    if not be.multilingual:
        a, c = normalize(a), normalize(c)
    return float(cosine(be.encode([a]), be.encode([c]))[0, 0])

pd.DataFrame({nom: {p: round(cos_paire(be, *ab), 3) for p, ab in paires.items()} for nom, be in modeles.items()})
""")

md("""
**Lecture.**

- TF-IDF ne compare que des mots identiques : 0 partout, y compris pour la traduction et la paraphrase.
- Word2Vec et fastText donnent un score à la paraphrase (≈ 0,57), mais presque autant à la paire de contrôle
  (≈ 0,35) : la moyenne de vecteurs de mots rapproche toutes les phrases « narratives » entre elles.
- SBERT n'a pas le cosinus le plus élevé sur la paraphrase (0,54), mais c'est le seul qui **sépare** nettement
  les sens proches des sens différents (écart paraphrase / contrôle ≈ 0,58, contre ≈ 0,22 pour Word2Vec et fastText),
  et le seul qui relie vraiment une phrase française à sa traduction anglaise (0,80).

Pour classer des livres, c'est cet écart qui compte : SBERT est donc le modèle par défaut. Les trois autres
restent dans l'application pour la comparaison (section 9).
""")

md("""
## 5. Zero-shot : comment un livre reçoit ses thèmes, son atmosphère, son style

Chaque étiquette (par exemple le thème « identité ») est décrite par une phrase. On calcule le cosinus entre
cette phrase et chaque synopsis, puis le **rang centile** du livre dans le catalogue : 0,95 signifie que le
livre est plus proche du thème que 95 % des livres. Aucune annotation manuelle n'est nécessaire.

Les étiquettes restent approximatives : pour *1984*, « Technologie, IA » vient de la surveillance par les
télécrans, et « Passage à l'âge adulte » est discutable. C'est pourquoi les thèmes ne sont qu'un critère parmi
d'autres dans le score, avec un poids que l'utilisateur règle lui-même.
""")

code("""
i = rec.title_index["1984"]
print(b.at[i, "title"], "—", b.at[i, "author"])
for kind, table in [("themes", labels.THEMES), ("atmospheres", labels.ATMOSPHERES), ("styles", labels.STYLES)]:
    k = rec.keys[kind]
    top = np.argsort(-rec.pct[kind][i])[:4]
    print(f"  {kind:12s}", ", ".join(f"{labels.fr(table, k[j])} ({rec.pct[kind][i, j]:.2f})" for j in top))
""")

md("""
## 6. Le score, critère par critère

Le profil reprend l'exemple du sujet, complété par des réponses de questionnaire (cases à cocher, Likert).
Chaque critère $k$ produit un score $s_k(b) \\in [0, 1]$ pour chaque livre $b$, puis :

$$S_{sem}(b) = \\frac{\\sum_k w_k\\, s_k(b)}{\\sum_k w_k}
\\qquad
S(b) = S_{sem}(b) - \\text{pénalité « à éviter »} - \\text{malus période / longueur}$$

C'est la formule de couverture du sujet ($\\sum W_i S_i / \\sum W_i$), appliquée à nos blocs de critères.
Les poids des thèmes, de l'atmosphère et du style viennent des curseurs d'importance (Likert 1 à 5).
""")

code("""
p = UserProfile(
    description=texte,
    genres=["psychologique", "contemporain"],                 # cases à cocher
    themes=["identite", "relations", "dilemmes_moraux"],       # choix multiples
    atmospheres=["sombre"],
    complexity=4, pace=2,                                       # Likert 1-5
    imp_themes=5, imp_atmosphere=3,                             # importance (Likert) = poids
    avoid="violence explicite",
)
r = rec.recommend(p)
print("poids w_k :", {CRITERIA_FR[k]: w for k, w in r["weights"].items()})
""")

code("""
# s_k(b) pour les trois livres recommandés, puis vérification de la formule à la main
rows = []
for i in r["top"]:
    row = {"livre": b.at[i, "title"]}
    row.update({CRITERIA_FR[k]: round(float(r["scores"][k][i]), 3) for k in r["weights"]})
    manuel = sum(r["weights"][k] * r["scores"][k][i] for k in r["weights"]) / sum(r["weights"].values())
    row.update({"S_sem (moteur)": round(float(r["semantic"][i]), 4), "S_sem (à la main)": round(float(manuel), 4),
                "pénalité": round(float(r["penalty"][i]), 3), "score final": round(float(r["total"][i]), 3)})
    rows.append(row)
pd.DataFrame(rows).set_index("livre").T
""")

md("""
## 7. Score de couverture par bloc et par genre

**Par bloc.** La contribution de chaque critère $w_k s_k / \\sum w$ montre quelle part du score vient de quel bloc.
Leur somme est le score sémantique : c'est le score de couverture agrégé sur plusieurs blocs demandé par le sujet.

**Par genre.** L'affinité de l'utilisateur avec chaque catégorie est la moyenne des 5 meilleurs scores du genre.
""")

code("""
contrib = pd.DataFrame({b.at[i, "title"][:35]: {CRITERIA_FR[k]: round(float(v[i]), 3) for k, v in r["contrib"].items()}
                        for i in r["top"]})
contrib.loc["= couverture (S_sem)"] = contrib.sum().round(3)
contrib
""")

code("""
r["by_genre"][["genre_fr", "score"]].round(3).head(12).reset_index(drop=True)
""")

md("""
## 8. Top 3 et explications

Les explications sont produites par règles à partir des résultats NLP : les trois critères qui contribuent le
plus, les étiquettes zero-shot au-dessus du seuil, et la phrase du synopsis la plus proche de la description
(cosinus phrase à phrase). Aucune IA générative n'intervient.
""")

code("""
for n, e in enumerate(r["explanations"], start=1):
    print(f"{n}. {e['title']} — {e['author']}   score {e['score']:.3f}")
    print("   critères principaux :", ", ".join(e["main_criteria"]))
    for line in e["lines"]:
        print("   •", line)
    if e["sentence"]:
        print(f"   phrase la plus proche (cos {e['sentence_sim']:.2f}) : « {e['sentence'][:140]} »")
    for note in e["notes"]:
        print("   !", note)
    print()
""")

md("""
## 9. Comparaison des quatre modèles

Évaluation sur 16 profils FR/EN (`eval/profiles.json`) en trois modes :

- **texte seul** : description seule ;
- **questionnaire complet** : comme dans l'application ;
- **questionnaire sans étagères** : le moteur n'utilise aucune donnée issue des étagères Goodreads.

La vérité terrain vient des étagères Goodreads : c'est une vérité « silver » (approximative). En mode complet,
le critère genre s'appuie en partie sur ces mêmes étagères, ce qui rend la mesure en partie circulaire.
Le troisième mode supprime ce biais. Commande : `python -m src.evaluation compare`.
""")

code("""
from src.evaluation import MODE_FR
ev = pd.read_csv(config.RESULTS / "eval_backends.csv")
ev["mode"] = ev["mode"].map(MODE_FR)
ev.pivot_table(index="backend", columns=["mode", "lang"], values="nDCG@3").loc[["tfidf", "word2vec", "fasttext", "sbert"]].round(3)
""")

md("""
- **Texte seul** (analyse sémantique pure) : en français, SBERT est nettement devant (nDCG@3 0,70 contre 0,19
  pour TF-IDF et 0,36 à 0,38 pour Word2Vec et fastText). C'est le seul modèle qui relie vraiment une requête
  française à des synopsis anglais. En anglais, Word2Vec fait jeu égal ou mieux (0,79 contre 0,71).
- **Questionnaire complet** : les écarts se resserrent (0,75 à 0,78 en français), mais ce mode est en partie
  circulaire.
- **Sans étagères** (mesure honnête) : tous les scores baissent, de 0,12 pour SBERT en français à 0,31 pour
  Word2Vec. SBERT reste le meilleur en français (0,66 contre 0,46 à 0,54) ; en anglais, fastText le dépasse (0,82).
""")

md("""
## 10. Difficulté rencontrée : la normalisation des scores

Première version : chaque cosinus était ramené entre 0 et 1 par un min-max écrêté au 99ᵉ centile. Le 1 % de
livres le plus proche (près de 300 livres) recevait donc exactement 1,0 et devenait ex aequo. Le départage se
faisait sur la complexité et le rythme par défaut, que l'utilisateur n'avait pas choisis. Exemple : *Gone Girl*
était classé 633ᵉ pour une description qui le décrivait presque mot pour mot.

Correction : borne haute = maximum réel, et les curseurs laissés à 3 (« sans préférence ») ne comptent plus.
""")

code("""
avant = pd.read_csv(config.RESULTS / "avant_correction" / "eval_backends.csv")
apres = pd.read_csv(config.RESULTS / "eval_backends.csv")
cmp = avant.merge(apres, on=["backend", "mode", "lang"], suffixes=(" avant", " après"))
cmp = cmp[cmp["mode"] == "text"][["backend", "lang", "nDCG@3 avant", "nDCG@3 après"]]
cmp["gain"] = (cmp["nDCG@3 après"] - cmp["nDCG@3 avant"]).round(3)
cmp.reset_index(drop=True)
""")

md("""
### Deuxième difficulté : le critère « livre aimé »

Le synopsis de *Gone Girl* commence par l'anniversaire de mariage de Nick et Amy. Comparé sur son seul
synopsis, le livre avait pour plus proches voisins des romances de mariage. Désormais, deux livres sont comparés
sur trois vues : le synopsis (50 %), le profil zero-shot thèmes / atmosphère / style (25 %) et le profil de genre (25 %).
""")

code("""
i = rec.title_index["gone girl"]
mix = config.LIKED_BOOK_MIX
c_syn = cosine(rec.E[i:i + 1], rec.E)[0]
c_mix = (mix["synopsis"] * c_syn + mix["labels"] * (rec.label_profile @ rec.label_profile[i])
         + mix["genre"] * (rec.genre_profile @ rec.genre_profile[i]))
voisins = {}
for nom, sc in [("synopsis seul (avant)", c_syn), ("trois vues (après)", c_mix)]:
    sc = sc.copy(); sc[i] = -9
    o = np.argsort(-sc)[:6]
    voisins[nom] = [f"{b.at[j, 'title'][:38]} ({labels.fr(labels.GENRES, b.at[j, 'genre_main'])})" for j in o]
pd.DataFrame(voisins)
""")

code("""
# sur les 300 livres les plus populaires : part des 10 plus proches voisins de même genre / même public
pop = b.sort_values("numRatings", ascending=False).index[:300].to_numpy()
g, pub = b["genre_main"].to_numpy(), b["public"].to_numpy()
out = {"synopsis seul": [[], []], "trois vues": [[], []]}
for i in pop:
    cs = cosine(rec.E[i:i + 1], rec.E)[0]
    cm = (mix["synopsis"] * cs + mix["labels"] * (rec.label_profile @ rec.label_profile[i])
          + mix["genre"] * (rec.genre_profile @ rec.genre_profile[i]))
    for nom, sc in [("synopsis seul", cs), ("trois vues", cm)]:
        sc = sc.copy(); sc[i] = -9
        nn = np.argsort(-sc)[:10]
        out[nom][0].append((g[nn] == g[i]).mean()); out[nom][1].append((pub[nn] == pub[i]).mean())
pd.DataFrame({k: {"même genre": f"{np.mean(a):.1%}", "même public": f"{np.mean(c):.1%}"} for k, (a, c) in out.items()})
""")

md("""
Le gain sur le genre est en partie attendu, puisque le genre entre dans le calcul. Le public (adulte, young adult,
jeunesse) n'y entre pas : sa hausse plus modeste est l'indicateur le plus honnête. Il reste des imperfections :
seul, *Gone Girl* attire encore des « cozy mysteries » comme *Murder With Peacocks*. Combiné à une description,
le top 3 devient cohérent (*Dear Wife*, *The Good Widow*, *The Brimstone Wedding*).
""")

md("""
## 11. Stockage structuré des réponses

Chaque recherche faite dans l'application (questionnaire, accueil ou chatbot) est enregistrée par
`src/storage.py` dans `data/responses/` :

- `responses.jsonl` : une ligne JSON complète par recherche (profil, réponses aux questions guidées, poids,
  top 3 avec le score de chaque critère) ;
- `responses.csv` : la même chose à plat, pour Excel ou pandas.

Voici l'enregistrement que produirait le profil de la section 6 (affiché ici sans écrire de fichier) :
""")

code("""
from src.storage import build_record
record = build_record(p, r, rec, source="notebook", guided={"livre_marquant": "Non", "sujets_a_eviter": "Oui"})
print(json.dumps(record, ensure_ascii=False, indent=2)[:1800])
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3",
                                                               "language": "python"},
                                                "language_info": {"name": "python"}})
NotebookClient(nb, timeout=900, kernel_name="python3", resources={"metadata": {"path": str(ROOT / "notebooks")}}).execute()
for c in nb.cells:      # avertissements techniques (chemins locaux) retirés des sorties
    if c.cell_type == "code":
        c.outputs = [o for o in c.outputs if o.get("name") != "stderr"]
nbf.write(nb, OUT)
print("écrit :", OUT)

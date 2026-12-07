# Recommandation sémantique de livres

Projet Big Data & Data Science, ECE ING5 Data & IA (2026-27), Thème 3 de l'Annexe I : recommandation de livres fondée sur les préférences littéraires.

L'utilisateur décrit ses goûts en langage naturel et répond à un questionnaire (choix guidés, échelles de Likert). Le système compare ces réponses aux synopsis d'un catalogue Goodreads au moyen d'embeddings, calcule un score pondéré par critère et renvoie les 3 livres les plus adaptés, chacun avec son score, ses critères principaux et une explication générée par règles.

## 1. Installation

```bash
python -m venv .venv && source .venv/bin/activate      # Windows : .venv\Scripts\activate
pip install -r requirements.txt
```

Le modèle SBERT (`paraphrase-multilingual-MiniLM-L12-v2`, environ 470 Mo) est téléchargé automatiquement au premier lancement.

## 2. Données

1. Télécharger `books_1.Best_Books_Ever.csv` sur https://zenodo.org/records/4265096
2. Le placer dans `data/raw/`

```bash
python -m src.data_prep                  # nettoyage + enrichissement   -> data/processed/books.parquet
python -m src.indexing --backend all     # embeddings des 4 modèles      -> artifacts/
streamlit run app/streamlit_app.py       # application web
```

Durée indicative sur un portable sans GPU : 1 min pour la préparation, 30 à 50 min pour l'indexation SBERT des 29 576 livres du catalogue.

Sans le vrai fichier, le pipeline peut être testé sur un jeu factice : `python -m pytest -q tests`.

## 3. Architecture

```
data/raw/                  CSV Zenodo (non versionné)
data/processed/            books.parquet, books_reference.csv, data_report.md
artifacts/<modèle>/        embeddings, scores zero-shot, projection UMAP
notebooks/01_exploration   analyse exploratoire du CSV brut
notebooks/02_analyse_semantique  pipeline sémantique et scoring pas à pas, exécuté (voir ci-dessous)
data/responses/            réponses des utilisateurs, JSONL + CSV (non versionné)
src/
  config.py                chemins, paramètres de nettoyage, poids et seuils
  labels.py                référentiels fermés : genres, thèmes, atmosphères, styles, périodes
  preprocessing.py         nettoyage, normalisation, tokenisation, détection de langue
  data_prep.py             Exigence 2 : construction du jeu de référence
  backends.py              Exigence 3 : TF-IDF, Word2Vec, fastText, SBERT
  indexing.py              pré-calcul des embeddings, zero-shot, UMAP, KMeans
  engine.py                Exigences 4 et 5 : scoring, top 3, explications
  evaluation.py            évaluation : comparaison des modèles, itérations de poids
  viz.py                   Exigence 6 : graphiques Plotly
  chatbot.py               Bonus B : assistant conversationnel
  storage.py               stockage structuré des réponses (JSONL + CSV)
app/                       interface Streamlit (6 pages)
eval/profiles.json         16 profils tests (FR + EN) et leur vérité terrain
tests/                     jeu factice et tests de bout en bout
```

## 4. Jeu de données de référence (Exigence 2)

**Origine.** *Best Books Ever* (Lorena Casanova Lozano, Zenodo 4265096) : environ 52 000 livres extraits de la liste Goodreads du même nom, avec titre, auteur, description, genres votés par les lecteurs (« étagères »), nombre de pages, dates, notes, cadre (setting) et récompenses.

**Prétraitement** (`src/data_prep.py`, journal chiffré dans `data/processed/data_report.md`) :

| Étape | Règle | Raison |
|---|---|---|
| Colonnes supprimées | `edition`, `coverImg` | inutiles pour l'analyse |
| Description | nettoyage HTML, URL, espaces ; ≥ 30 mots | un synopsis trop court ne permet pas de comparaison sémantique |
| Langue | `English` | homogénéité des synopsis |
| Fiction | « Fiction » dans les 8 premières étagères, ou 1re étagère de fiction | le sujet porte sur les préférences littéraires |
| Doublons | titre normalisé + auteur principal, puis description identique ; on garde l'édition la plus notée | éditions multiples |
| Popularité | aucun seuil par défaut (`min_num_ratings = 0`, `max_books = None` dans `config.py`) | catalogue complet ; on peut fixer un minimum de notes ou un top N pour accélérer l'indexation |
| Auteur | 1er auteur, sans « (Goodreads Author) », « (Translator) »… | affichage et diversité du top 3 |

**Colonnes construites :**

| Colonne | Méthode |
|---|---|
| `genres_macro`, `genre_main` | rattachement des étagères Goodreads à 12 genres fermés, pondéré par le rang de l'étagère (les premières ont le plus de votes) |
| `themes`, `atmosphere`, `style` | zero-shot par similarité : cosinus entre l'embedding SBERT du synopsis et une phrase décrivant chaque libellé, puis rang centile dans le catalogue |
| `keywords` | 8 termes TF-IDF (uni- et bi-grammes) par synopsis ; option `--keybert` |
| `public`, `age_min` | Jeunesse (Childrens, Middle Grade…), Young Adult, Adulte |
| `period` | étagères (Medieval, Victorian, World War II, Dystopia…), puis année de publication ; « inconnu » pour les mondes imaginaires |
| `complexity` (1-5) | quintiles de : rang de pages + difficulté lexicale du synopsis (Flesch-Kincaid, mots longs) + signaux d'étagères (Classics +, Childrens −) |
| `pace` (1-5) | quintiles de : étagères (Thriller +, Literary Fiction −), vocabulaire (« page-turner », « contemplative ») et longueur |

**Relations catégories / caractéristiques / livres** : chaque livre est relié à plusieurs genres (score par genre), à des thèmes, atmosphères et styles (score par libellé). Une matrice d'affinité entre genres, calculée sur les embeddings des descriptions de genres, relie les catégories entre elles (par exemple Polar et Psychologique sont proches).

Le fichier `data/processed/books_reference.csv` suit la structure suggérée : `BookID | Genre | Title | Author | Synopsis | Themes | Style | Keywords` (+ atmosphère, public, période, complexité, rythme, pages).

## 5. Moteur sémantique (Exigence 3)

Quatre représentations, même interface (`fit`, `encode` vers des vecteurs normalisés L2) :

| Modèle | Type | Détail |
|---|---|---|
| TF-IDF | mots-clés (baseline) | uni- et bi-grammes, stop words FR/EN |
| Word2Vec | embeddings de mots statiques | skip-gram 200 dim. entraîné sur les synopsis, moyenne pondérée SIF |
| fastText | embeddings statiques à sous-mots | idem, n-grammes de caractères 3-5 (mots rares, fautes) |
| SBERT | embeddings contextuels de phrases | `paraphrase-multilingual-MiniLM-L12-v2`, 384 dim., 50+ langues |

**Pourquoi SBERT multilingue.** Les synopsis sont en anglais et l'utilisateur écrit en français. Un modèle multilingue projette les deux langues dans le même espace : « dilemmes moraux » est proche de « moral dilemmas » sans traduction. SBERT encode la phrase entière en tenant compte du contexte (« a cold case » n'a rien à voir avec le froid), là où TF-IDF et Word2Vec moyennent des mots. Il est entraîné sur des paires de paraphrases, ce qui correspond à notre tâche : comparer une description de goûts et un synopsis qui ne partagent pas forcément les mêmes mots. La version MiniLM reste assez rapide pour un CPU.

**Pourquoi la similarité cosinus.** Elle mesure l'orientation des vecteurs et non leur norme : un synopsis long et une description courte restent comparables. Les vecteurs étant normalisés, le cosinus se réduit à un produit scalaire, calculé en une opération matricielle sur tout le catalogue.

**Négation.** Les embeddings rapprochent « pas de romance » de « romance ». Le questionnaire sépare donc ce qu'on aime et ce qu'on veut éviter, et le chatbot extrait les négations par règles.

**Clustering.** KMeans (12 groupes) et projection UMAP des synopsis pour la carte de similarité, sur laquelle l'utilisateur est projeté.

## 6. Formule de scoring (Exigence 4)

Chaque critère k donne un score s_k(b) dans [0, 1] pour le livre b :

| Critère | s_k | Poids w_k |
|---|---|---|
| Description libre | cos(texte, synopsis), min-max entre le 1er centile et le maximum des candidats | 3 |
| Livre aimé | 0,5 × cos(synopsis) + 0,25 × cos(profil zero-shot thèmes/atmosphère/style) + 0,25 × cos(profil de genre), même normalisation | 3 |
| Thèmes | moyenne des rangs centiles du livre pour les thèmes choisis (+ cos du champ « autre thème ») | Likert importance thèmes (1-5) |
| Atmosphère | même principe | Likert importance atmosphère (1-5) |
| Style | même principe, confirmé par les étagères (Poetry, Short Stories…) | Likert importance style (1-5) |
| Genre | max_u max_g A[u,g] · G[b,g] ; G = 0,6 étagères + 0,4 zero-shot ; A = affinité entre genres | 2 |
| Complexité | 1 − \|u − l\| / 4, ignoré si u = 3 (« sans préférence ») | 1 |
| Rythme | 1 − \|u − l\| / 4, ignoré si u = 3 | 1 |

```
S_sem(b) = Σ_k w_k · s_k(b) / Σ_k w_k               (critères renseignés seulement)
S(b)     = S_sem(b) − w6 · max(0, s_éviter(b) − τ) / (1 − τ) − δ_période − δ_longueur
```

- w6 = 0,6 et τ = 0,55 : seuls les livres nettement proches du texte « à éviter » sont pénalisés.
- δ = 0,05 pour une période ou une longueur différente (filtres souples).
- Filtres durs : âge (< 13 ans : jeunesse ; 13-17 ans : jeunesse et YA), livre aimé exclu.
- Diversité : un livre par auteur dans le top 3.
- Seuil d'affichage : sous 0,35, la correspondance est signalée comme faible.

**Correction de la normalisation (itération documentée).** La première version normalisait la
similarité de description entre P1 et P99, en écrêtant au-dessus. Les quelque 300 synopsis les plus
proches (1 % du catalogue de 29 576 livres) recevaient alors tous 1,0 et devenaient ex aequo ; leur ordre
était décidé par la complexité et le rythme, laissés à 3/5 par défaut. Exemple : pour « une femme disparaît
le jour de son anniversaire de mariage et son mari devient le principal suspect », *Gone Girl* est 2e par
similarité mais était classé 633e. Correction : borne haute = maximum (plus d'écrêtage) et complexité /
rythme exclus du score quand l'utilisateur les laisse à 3. *Gone Girl* remonte à la 2e place.
Résultats avant / après : `results/correction_scoring.md`.

**Justification.** La moyenne pondérée reprend le *coverage score* du sujet. Le texte libre et le livre aimé pèsent le plus, car ce sont les signaux les plus riches. Les poids des thèmes, du style et de l'atmosphère viennent directement des réponses Likert : l'utilisateur règle lui-même l'importance des critères. Le min-max robuste rend comparables des cosinus qui n'ont pas la même échelle selon le modèle (0,2 à 0,6 pour SBERT, 0 à 0,3 pour TF-IDF). Le rang centile pour les thèmes évite qu'un libellé générique (« relations personnelles ») domine tous les livres. Le livre aimé n'est pas comparé sur son seul synopsis : celui de *Gone Girl* parle surtout d'un anniversaire de mariage, et ses plus proches voisins étaient des romances. En ajoutant les profils zero-shot et de genre, sur les 300 livres les plus populaires, la part des 10 plus proches voisins de même genre passe de 44,7 % à 77,6 %. Ce chiffre est en partie attendu, puisque le genre entre dans le calcul. La part de même public (adulte, YA, jeunesse), qui n'y entre pas, passe de 66,4 % à 70,0 %. La moyenne des embeddings de toutes les phrases du synopsis a aussi été testée : elle ne corrigeait pas le problème. La pénalité, plutôt qu'un filtre, laisse passer un livre excellent sur le reste qui ne contient qu'un peu de l'élément à éviter.

**Agrégation par catégorie.** Affinité par genre = moyenne des 5 meilleurs scores du genre ; couverture des thèmes = rang centile de chaque livre recommandé pour chaque thème choisi.

## 7. Recommandations et explications (Exigence 5)

Pour chaque livre du top 3 : score global (et score sémantique avant pénalités), score par critère, les 3 critères qui contribuent le plus (w_k · s_k / Σw), et des phrases générées par modèles de texte à partir des scores :

> Traite de vos thèmes : Dilemmes moraux (0,97), Identité, quête de soi (0,75).
> Synopsis très proche de votre description (cosinus 0,62, top 1 % du catalogue).
> Phrase du synopsis la plus proche de votre description : « … » (cosinus 0,58).

La phrase citée est trouvée en comparant votre texte à chaque phrase du synopsis.

## 8. Évaluation (justification du choix de modèle, Exigence 3)

```bash
python -m src.evaluation compare         # results/eval_backends.csv / .md, eval_details.csv
python -m src.evaluation tune            # results/iterations.csv (ajouté à chaque exécution)
```

- 16 profils tests (`eval/profiles.json`) rédigés en français et en anglais.
- Vérité terrain : un livre est pertinent s'il porte les étagères Goodreads attendues (votes des lecteurs, indépendants du synopsis). Exemple : profil « dystopie » → étagère *Dystopia*.
- Trois modes :
  - **texte seul** : compare les modèles d'embeddings à armes égales ;
  - **questionnaire complet** : tout le système, tel que l'application le calcule ;
  - **questionnaire sans étagères** : mesure non circulaire. Le moteur n'utilise aucune donnée issue des étagères Goodreads : genre et style viennent du zero-shot seulement, et complexité, rythme et période, eux aussi dérivés des étagères, sont neutralisés (`Recommender.without_shelves()`).
- Métriques : Precision@3, nDCG@3, Precision@10, MRR.
- Itérations de poids et seuils : v0 poids égaux, v1 défaut, v2 description dominante, v3 genre renforcé, v4 sans complexité ni rythme, v5 filtres souples forts, v6 pénalité forte.

**Résultats (nDCG@3, 29 576 livres, 16 profils)**

| Modèle | Texte seul FR | Texte seul EN | Complet FR | Complet EN | Sans étagères FR | Sans étagères EN |
|---|---|---|---|---|---|---|
| TF-IDF | 0,19 | 0,57 | 0,75 | 0,72 | 0,54 | 0,61 |
| Word2Vec | 0,38 | 0,79 | 0,78 | 0,82 | 0,47 | 0,68 |
| fastText | 0,36 | 0,77 | 0,77 | 0,80 | 0,46 | 0,82 |
| **SBERT** | **0,70** | 0,71 | **0,78** | 0,77 | **0,66** | 0,70 |

Lecture :

- **En français, SBERT est nettement devant** en texte seul et dans le mode non circulaire. C'est le seul modèle multilingue : il relie une requête française à des synopsis anglais. C'est ce qui justifie son choix par défaut, l'application étant en français.
- **En anglais, les modèles statiques font jeu égal ou mieux** (fastText 0,82 sans étagères). Ils ont été entraînés sur le corpus même des synopsis.
- **Le mode complet est gonflé par la circularité.** Sans étagères, les scores baissent de 0,12 (SBERT FR) à 0,31 (Word2Vec FR). Les écarts entre modèles réapparaissent alors.

**Itérations de réglage** (`results/iterations.csv`, SBERT, FR, questionnaire complet) :

| Itération | nDCG@3 | P@3 | MRR |
|---|---|---|---|
| v0 poids égaux | 0,73 | 0,71 | 0,84 |
| **v1 défaut (retenu)** | 0,78 | 0,79 | 0,82 |
| v2 description dominante | 0,79 | 0,79 | 0,86 |
| v3 genre renforcé | 0,83 | 0,83 | 0,86 |
| v4 sans complexité ni rythme | 0,77 | 0,79 | 0,80 |
| v5 filtres souples forts | 0,78 | 0,79 | 0,82 |
| v6 pénalité forte | 0,78 | 0,79 | 0,82 |

v3 obtient le meilleur score, mais c'est précisément le critère circulaire : renforcer le genre, c'est s'appuyer davantage sur les étagères qui servent à juger. Nous gardons donc v1. Sur 16 profils, un profil représente 0,06 de P@3 : les écarts de moins de 0,05 entre v1, v2, v4, v5 et v6 ne sont pas significatifs. v6 ne change rien, car aucun profil test ne déclare d'élément à éviter.

**Limites.** Vérité terrain approximative (les étagères Goodreads sont bruitées) ; en mode complet, le critère genre utilise aussi les étagères, ce qui favorise le score (d'où le troisième mode) ; seulement 16 profils ; descriptions marketing (« un page-turner inoubliable ») peu informatives ; catalogue anglophone et biaisé vers les livres populaires ; complexité et rythme sont des estimations heuristiques ; ambiguïté du siècle dans les dates `mm/dd/yy`.

## 9. Interface (Exigences 1 et 6)

| Page | Contenu |
|---|---|
| Questionnaire | 2 questions guidées oui/non avec question de suivi (livre marquant → lequel et pourquoi ; sujets à éviter → lesquels), questions ouvertes, genres en cases à cocher, thèmes, atmosphère, style, période, longueur, âge, 5 échelles de Likert, « à éviter » libre + cases |
| Résultats | synthèse du profil, top 3 expliqué, radar par critère, affinité par genre, décomposition du score, couverture des thèmes, carte UMAP, distribution des scores, top 10 |
| Comment ça marche | pipeline, formule, zero-shot sur un exemple, calcul étape par étape pour votre profil |
| Chatbot | conversation guidée |
| Évaluation | comparaison des modèles et itérations |

Le modèle d'embeddings se change dans la barre latérale.

**Stockage des réponses.** Chaque recherche (questionnaire, accueil, chatbot) est enregistrée par `src/storage.py` dans `data/responses/` :

- `responses.jsonl` : une ligne JSON par recherche, avec le profil complet, les réponses aux questions guidées, les poids et le top 3 avec le score de chaque critère ;
- `responses.csv` : la même chose à plat, avec un livre recommandé par colonne, lisible dans Excel.

Ces fichiers ne sont pas versionnés, car ils contiennent les saisies des utilisateurs. `src.storage.load_responses()` les relit.

**Notebooks.** `notebooks/02_analyse_semantique.ipynb` montre, avec ses sorties, chaque étape sur un exemple : prétraitement, embeddings et cosinus, comparaison des 4 modèles sur paraphrase, traduction et contrôle, zero-shot, calcul du score vérifié à la main, couverture par bloc et par genre, explications, évaluation et correction de la normalisation.

## 10. Bonus B : assistant de lecture (chatbot)

`src/chatbot.py`, sans IA générative. **Il ne refait pas le questionnaire** : il le complète. Le questionnaire construit un profil complet en une fois ; l'assistant travaille sur le classement obtenu et l'ajuste par petites touches. Il ne choisit jamais un livre lui-même : chaque liste vient de `Recommender.recommend()` et chaque explication des scores du moteur.

| Rôle (sujet, Bonus B) | Ce que fait l'assistant | Exemple |
|---|---|---|
| S'appuyer sur le moteur | reprend le profil et le classement du questionnaire ou de l'accueil | « Je reprends le classement de votre questionnaire : 1. … » |
| Expliquer | scores par critère, phrase du synopsis la plus proche | « pourquoi le 2 ? » |
| Aider à choisir | tableau critère par critère et conseil fondé sur le critère au poids le plus fort | « compare le 1 et le 3 », « lequel choisir ? » |
| Lever un doute | rang du livre dans le classement, critères où il perd face au top 3, pénalités, filtre d'âge, règle « un livre par auteur » | « pourquoi pas *Dune* ? » |
| Présenter un livre | synopsis, année, pages, complexité et rythme estimés | « de quoi parle le 1 ? » |
| Mettre à jour le profil | ajustements, négations, retrait d'un critère, livre de référence, puis relance du moteur | « moins sombre », « pas trop long », « enlève romance », « plus comme le 2 » |
| Aider à exprimer ses préférences | une phrase suffit pour lancer le moteur ; si la demande est vague, le moteur rapproche le message des genres et ambiances du référentiel (cosinus SBERT) et propose des pistes | « je ne sais pas quoi lire » |
| Reformuler | phrase transmise au moteur, affichée à chaque relance et dans le panneau latéral | « Si je reformule : vous cherchez un polar sans ambiance sombre ni violence » |
| Clarifier | une seule question quand il manque de quoi lancer le moteur ; arbitrage des préférences contradictoires | « sombre et lumineuse : laquelle compte le plus ? » |

**Négations.** Les embeddings gèrent mal « ne… pas » : la phrase « pas trop violent » est proche de « violent ». Les négations sont donc traitées par règles. Ce qui suit le marqueur (« pas », « pas trop », « rien de trop », « sans », « moins », « je n'ai pas envie de »…) est retiré des préférences positives et envoyé dans « à éviter », qui produit une pénalité dans le score. Pour la longueur, la complexité et le rythme, la négation règle directement le critère : « pas trop long » donne une longueur moyenne. Des exceptions évitent les faux positifs (« au moins », « sans doute », « je ne sais pas quoi lire »).

Les échanges qui produisent un classement sont enregistrés comme les autres réponses (`data/responses/`, source `chatbot`). Test en console : `python -m src.chatbot sbert`.

## 11. Répartition

| Membre | Partie | Fichiers principaux |
|---|---|---|
| **Samson** | Questionnaire et jeu de données de référence (Exigences 1 et 2) : collecte des réponses, questions guidées, stockage JSON/CSV, nettoyage du catalogue Goodreads. Partie technique : architecture du projet, choix des technologies (Python, Streamlit, sentence-transformers, gensim, scikit-learn, UMAP, Plotly), pipeline d'exécution (préparation → indexation → application), installation, versions figées et tests automatisés | `app/pages/1_Questionnaire.py`, `src/data_prep.py`, `src/storage.py`, `src/config.py`, `requirements.txt`, `tests/`, `notebooks/01_exploration.ipynb` |
| **Oumar** | Moteur sémantique, scoring et recommandation (Exigences 3, 4 et 5) : embeddings, similarité cosinus, zero-shot, score de couverture, top 3 expliqué | `src/backends.py`, `src/indexing.py`, `src/engine.py`, `notebooks/02_analyse_semantique.ipynb` |
| **Wendy** | Évaluation, visualisation et application web (Exigence 6) : comparaison des 4 modèles, mode non circulaire, graphiques, carte, pages Résultats et Évaluation | `src/evaluation.py`, `src/viz.py`, `app/pages/2_Resultats.py`, `app/pages/5_Evaluation.py` |
| **Fortune** | Assistant de lecture (Bonus B) : compréhension des messages, négations, reformulation, ajustement du profil, appel au moteur | `src/chatbot.py`, `app/pages/4_Chatbot.py` |

Le support de présentation est préparé ensemble : chaque membre rédige les diapositives de sa partie.
"# Projet-NLP" 

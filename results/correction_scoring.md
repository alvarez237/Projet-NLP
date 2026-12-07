# Correction de la normalisation du score

Évaluation `python -m src.evaluation compare` sur les 16 profils de `eval/profiles.json` (FR et EN),
catalogue de 29 576 livres, avant et après la correction décrite dans le README (section 6).

| backend   | mode                  | lang   |   nDCG@3 avant |   nDCG@3 après |   P@3 avant |   P@3 après |   MRR avant |   MRR après |
|:----------|:----------------------|:-------|---------------:|---------------:|------------:|------------:|------------:|------------:|
| tfidf     | texte seul            | fr     |          0.239 |          0.191 |       0.250 |       0.208 |       0.303 |       0.286 |
| tfidf     | texte seul            | en     |          0.426 |          0.573 |       0.396 |       0.562 |       0.611 |       0.740 |
| tfidf     | questionnaire complet | fr     |          0.739 |          0.750 |       0.729 |       0.750 |       0.834 |       0.812 |
| tfidf     | questionnaire complet | en     |          0.802 |          0.717 |       0.812 |       0.708 |       0.854 |       0.833 |
| word2vec  | texte seul            | fr     |          0.298 |          0.375 |       0.292 |       0.375 |       0.431 |       0.460 |
| word2vec  | texte seul            | en     |          0.562 |          0.794 |       0.562 |       0.792 |       0.694 |       0.844 |
| word2vec  | questionnaire complet | fr     |          0.731 |          0.779 |       0.729 |       0.771 |       0.809 |       0.849 |
| word2vec  | questionnaire complet | en     |          0.794 |          0.823 |       0.812 |       0.792 |       0.833 |       0.953 |
| fasttext  | texte seul            | fr     |          0.287 |          0.360 |       0.292 |       0.354 |       0.452 |       0.447 |
| fasttext  | texte seul            | en     |          0.573 |          0.769 |       0.562 |       0.771 |       0.672 |       0.825 |
| fasttext  | questionnaire complet | fr     |          0.765 |          0.769 |       0.750 |       0.750 |       0.869 |       0.869 |
| fasttext  | questionnaire complet | en     |          0.798 |          0.802 |       0.792 |       0.812 |       0.875 |       0.840 |
| sbert     | texte seul            | fr     |          0.309 |          0.702 |       0.312 |       0.688 |       0.455 |       0.793 |
| sbert     | texte seul            | en     |          0.400 |          0.713 |       0.417 |       0.688 |       0.553 |       0.840 |
| sbert     | questionnaire complet | fr     |          0.769 |          0.783 |       0.771 |       0.792 |       0.839 |       0.822 |
| sbert     | questionnaire complet | en     |          0.798 |          0.769 |       0.812 |       0.771 |       0.844 |       0.812 |

Lecture : le gain est fort en « texte seul » pour les modèles d'embeddings (SBERT FR : nDCG@3 0,309 → 0,702),
parce que l'ordre des meilleurs synopsis n'est plus écrasé par l'écrêtage. En questionnaire complet,
les écarts sont faibles et de signe variable selon le modèle (SBERT EN : 0,798 → 0,769, TF-IDF EN : 0,802 → 0,717).

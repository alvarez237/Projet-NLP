# Comparaison des modèles

16 profils tests, vérité terrain = étagères Goodreads.
mode text = description libre seule ; full = questionnaire complet ; full_noshelf = questionnaire complet sans aucune donnée issue des étagères (non circulaire).

| backend   | mode         | lang   |   P@3 |   nDCG@3 |   P@10 |   MRR |
|:----------|:-------------|:-------|------:|---------:|-------:|------:|
| tfidf     | text         | fr     | 0.208 |    0.191 |  0.262 | 0.286 |
| tfidf     | text         | en     | 0.562 |    0.573 |  0.594 | 0.74  |
| tfidf     | full         | fr     | 0.75  |    0.75  |  0.7   | 0.812 |
| tfidf     | full         | en     | 0.708 |    0.717 |  0.775 | 0.833 |
| tfidf     | full_noshelf | fr     | 0.542 |    0.544 |  0.45  | 0.69  |
| tfidf     | full_noshelf | en     | 0.583 |    0.613 |  0.575 | 0.828 |
| word2vec  | text         | fr     | 0.375 |    0.375 |  0.356 | 0.46  |
| word2vec  | text         | en     | 0.792 |    0.794 |  0.737 | 0.844 |
| word2vec  | full         | fr     | 0.771 |    0.779 |  0.712 | 0.849 |
| word2vec  | full         | en     | 0.792 |    0.823 |  0.806 | 0.953 |
| word2vec  | full_noshelf | fr     | 0.479 |    0.467 |  0.531 | 0.57  |
| word2vec  | full_noshelf | en     | 0.688 |    0.681 |  0.644 | 0.762 |
| fasttext  | text         | fr     | 0.354 |    0.36  |  0.319 | 0.447 |
| fasttext  | text         | en     | 0.771 |    0.769 |  0.731 | 0.825 |
| fasttext  | full         | fr     | 0.75  |    0.769 |  0.737 | 0.869 |
| fasttext  | full         | en     | 0.812 |    0.802 |  0.806 | 0.84  |
| fasttext  | full_noshelf | fr     | 0.479 |    0.46  |  0.506 | 0.575 |
| fasttext  | full_noshelf | en     | 0.812 |    0.823 |  0.625 | 0.896 |
| sbert     | text         | fr     | 0.688 |    0.702 |  0.65  | 0.793 |
| sbert     | text         | en     | 0.688 |    0.713 |  0.638 | 0.84  |
| sbert     | full         | fr     | 0.792 |    0.783 |  0.738 | 0.822 |
| sbert     | full         | en     | 0.771 |    0.769 |  0.744 | 0.812 |
| sbert     | full_noshelf | fr     | 0.667 |    0.662 |  0.587 | 0.727 |
| sbert     | full_noshelf | en     | 0.708 |    0.695 |  0.544 | 0.719 |
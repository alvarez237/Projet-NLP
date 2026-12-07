# Comparaison des modèles

16 profils tests, vérité terrain = étagères Goodreads.
mode text = description libre seule ; full = questionnaire complet.

| backend   | mode   | lang   |   P@3 |   nDCG@3 |   P@10 |   MRR |
|:----------|:-------|:-------|------:|---------:|-------:|------:|
| tfidf     | text   | fr     | 0.25  |    0.239 |  0.281 | 0.303 |
| tfidf     | text   | en     | 0.396 |    0.426 |  0.419 | 0.611 |
| tfidf     | full   | fr     | 0.729 |    0.739 |  0.706 | 0.834 |
| tfidf     | full   | en     | 0.812 |    0.802 |  0.8   | 0.854 |
| word2vec  | text   | fr     | 0.292 |    0.298 |  0.294 | 0.431 |
| word2vec  | text   | en     | 0.562 |    0.562 |  0.519 | 0.694 |
| word2vec  | full   | fr     | 0.729 |    0.731 |  0.688 | 0.809 |
| word2vec  | full   | en     | 0.812 |    0.794 |  0.781 | 0.833 |
| fasttext  | text   | fr     | 0.292 |    0.287 |  0.294 | 0.452 |
| fasttext  | text   | en     | 0.562 |    0.573 |  0.544 | 0.672 |
| fasttext  | full   | fr     | 0.75  |    0.765 |  0.769 | 0.869 |
| fasttext  | full   | en     | 0.792 |    0.798 |  0.781 | 0.875 |
| sbert     | text   | fr     | 0.312 |    0.309 |  0.369 | 0.455 |
| sbert     | text   | en     | 0.417 |    0.4   |  0.381 | 0.553 |
| sbert     | full   | fr     | 0.771 |    0.769 |  0.738 | 0.839 |
| sbert     | full   | en     | 0.812 |    0.798 |  0.744 | 0.844 |
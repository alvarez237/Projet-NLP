"""Référentiels fermés utilisés par le questionnaire et par l'enrichissement.

Chaque entrée a :
- un libellé français (affiché dans l'interface),
- une description anglaise (le catalogue est en anglais ; elle sert à la
  classification zero-shot par similarité d'embeddings),
- pour les genres, la liste des étagères Goodreads qui y sont rattachées.
"""

# --------------------------------------------------------------------- genres
GENRES = {
    "contemporain": {
        "fr": "Roman contemporain / littéraire",
        "en": "contemporary literary fiction about modern everyday life and relationships",
        "shelves": ["Contemporary", "Literary Fiction", "Realistic Fiction", "Womens Fiction",
                    "Family", "Drama", "Adult Fiction", "Literature"],
    },
    "classique": {
        "fr": "Classique",
        "en": "classic literature, canonical novels from past centuries",
        "shelves": ["Classics", "Classic Literature", "Russian Literature", "French Literature",
                    "Victorian", "19th Century", "Gothic", "Literature"],
    },
    "psychologique": {
        "fr": "Psychologique",
        "en": "psychological novel exploring the mind, emotions, identity and inner conflicts",
        "shelves": ["Psychology", "Psychological Thriller", "Mental Health", "Mental Illness",
                    "Philosophy", "Existentialism"],
    },
    "polar_thriller": {
        "fr": "Polar / Thriller",
        "en": "crime, mystery, detective investigation, thriller and suspense",
        "shelves": ["Mystery", "Thriller", "Crime", "Suspense", "Mystery Thriller",
                    "Detective", "Psychological Thriller", "Murder Mystery", "Noir", "Legal Thriller"],
    },
    "sf": {
        "fr": "Science-fiction / Dystopie",
        "en": "science fiction, future societies, technology, space, dystopia",
        "shelves": ["Science Fiction", "Dystopia", "Space", "Cyberpunk", "Post Apocalyptic",
                    "Apocalyptic", "Science Fiction Fantasy", "Time Travel", "Space Opera", "Aliens"],
    },
    "fantasy": {
        "fr": "Fantasy",
        "en": "fantasy with magic, imaginary worlds, quests and mythical creatures",
        "shelves": ["Fantasy", "High Fantasy", "Epic Fantasy", "Urban Fantasy", "Magic",
                    "Paranormal", "Dragons", "Fairy Tales", "Mythology", "Vampires", "Fae"],
    },
    "romance": {
        "fr": "Romance",
        "en": "romance novel centered on a love story",
        "shelves": ["Romance", "Contemporary Romance", "Historical Romance", "Paranormal Romance",
                    "Chick Lit", "New Adult", "Love", "Regency"],
    },
    "historique": {
        "fr": "Roman historique",
        "en": "historical fiction set in a real past era",
        "shelves": ["Historical Fiction", "Historical", "World War II", "War", "Military Fiction",
                    "Holocaust", "Medieval", "Historical Romance"],
    },
    "horreur": {
        "fr": "Horreur / Fantastique",
        "en": "horror, supernatural fear, ghosts, monsters",
        "shelves": ["Horror", "Ghosts", "Supernatural", "Zombies", "Gothic", "Dark"],
    },
    "aventure": {
        "fr": "Aventure",
        "en": "adventure story with journeys, action and exploration",
        "shelves": ["Adventure", "Action", "Survival", "Westerns", "Pirates"],
    },
    "humour": {
        "fr": "Humour / Satire",
        "en": "humorous, comic or satirical fiction",
        "shelves": ["Humor", "Comedy", "Satire", "Funny"],
    },
    "poesie_theatre": {
        "fr": "Poésie / Théâtre / Nouvelles",
        "en": "poetry, plays, theatre and short story collections",
        "shelves": ["Poetry", "Plays", "Drama", "Theatre", "Short Stories", "Anthologies"],
    },
}

# --------------------------------------------------------------------- thèmes
THEMES = {
    "identite": ("Identité, quête de soi", "search for identity and self-discovery, who am I"),
    "relations": ("Relations personnelles", "complex personal relationships between people"),
    "famille": ("Famille", "family bonds, parents and children, siblings, family secrets"),
    "amour": ("Amour", "love, passion and romantic relationship"),
    "amitie": ("Amitié", "friendship and loyalty between friends"),
    "dilemmes_moraux": ("Dilemmes moraux", "moral dilemmas, ethical choices, guilt and conscience"),
    "deuil": ("Deuil, perte", "grief, loss, death of a loved one, mourning"),
    "pouvoir": ("Pouvoir, politique", "power, politics, ambition, rulers and rebellion"),
    "guerre": ("Guerre", "war, soldiers, battles and the cost of conflict"),
    "crime_justice": ("Crime, justice", "crime, murder, investigation and justice"),
    "survie": ("Survie", "survival against danger, hardship and death"),
    "initiation": ("Passage à l'âge adulte", "coming of age, growing up, adolescence"),
    "liberte": ("Liberté, oppression", "freedom versus oppression, totalitarian control, resistance"),
    "societe": ("Société, classes sociales", "society, social class, inequality, social critique"),
    "solitude": ("Solitude, isolement", "loneliness, isolation and alienation"),
    "folie": ("Folie, santé mentale", "madness, mental illness, obsession and trauma"),
    "foi": ("Religion, spiritualité", "religion, faith, spirituality and the meaning of life"),
    "nature": ("Nature", "nature, wilderness, animals and the natural world"),
    "technologie": ("Technologie, IA", "technology, artificial intelligence, science and machines"),
    "memoire": ("Mémoire, passé", "memory, the past, secrets resurfacing, nostalgia"),
    "voyage": ("Voyage, exploration", "journey, travel, exploration of unknown lands"),
    "magie": ("Magie, surnaturel", "magic, supernatural powers and enchantment"),
    "vengeance_trahison": ("Vengeance, trahison", "betrayal, revenge and deception"),
    "redemption": ("Rédemption", "redemption, second chances and forgiveness"),
}

# ----------------------------------------------------------------- atmosphère
ATMOSPHERES = {
    "sombre": ("Sombre", "dark, grim and bleak atmosphere"),
    "lumineuse": ("Lumineuse, optimiste", "uplifting, hopeful and heartwarming atmosphere"),
    "melancolique": ("Mélancolique", "melancholic, wistful and bittersweet mood"),
    "angoissante": ("Angoissante", "tense, suspenseful, anxious and frightening atmosphere"),
    "humoristique": ("Humoristique", "funny, witty and lighthearted tone"),
    "romantique": ("Romantique", "romantic and sensual atmosphere"),
    "mysterieuse": ("Mystérieuse", "mysterious atmosphere full of secrets and enigmas"),
    "epique": ("Épique", "epic, grand scale adventure with high stakes"),
    "onirique": ("Onirique, poétique", "dreamlike, poetic and surreal atmosphere"),
    "realiste": ("Réaliste, crue", "raw, gritty and realistic depiction of life"),
    "reconfortante": ("Réconfortante", "cozy, comforting and gentle story"),
}

# ----------------------------------------------------------------- style
STYLES = {
    "premiere_personne": ("Narration à la 1re personne", "told in the first person by the narrator, I"),
    "dialogues": ("Riche en dialogues", "dialogue driven story with lots of conversations"),
    "poetique": ("Écriture poétique, lyrique", "lyrical, poetic and beautiful prose"),
    "epistolaire": ("Épistolaire, journal", "told through letters, diary entries or documents"),
    "multi_pov": ("Points de vue multiples", "multiple narrators and alternating points of view"),
    "contemplatif": ("Descriptif, contemplatif", "slow, descriptive and contemplative writing"),
    "satirique": ("Ironique, satirique", "ironic, satirical and witty writing"),
    "minimaliste": ("Minimaliste, épuré", "sparse, minimalist and direct writing"),
    "non_lineaire": ("Non linéaire", "non linear structure with flashbacks and shifting timelines"),
    "nouvelles": ("Recueil de nouvelles", "collection of short stories"),
}
# étagères Goodreads qui confirment un style
STYLE_SHELVES = {
    "poetique": ["Poetry"],
    "epistolaire": ["Epistolary"],
    "satirique": ["Satire", "Humor"],
    "nouvelles": ["Short Stories", "Anthologies"],
}

# ----------------------------------------------------------------- période
PERIODS = {
    "indifferent": "Indifférent",
    "antiquite": "Antiquité",
    "moyen_age": "Moyen Âge",
    "xix": "XIXe siècle",
    "xx": "XXe siècle",
    "contemporain": "Contemporain",
    "futur": "Futur",
}
PERIOD_SHELVES = {
    "antiquite": ["Ancient History", "Greek Mythology", "Roman", "Ancient", "Egypt", "Mythology"],
    "moyen_age": ["Medieval", "Arthurian", "Vikings", "Middle Ages", "Tudor Period"],
    "xix": ["Victorian", "19th Century", "Regency", "Civil War", "Historical Romance"],
    "xx": ["World War II", "World War I", "Holocaust", "20th Century", "1920s", "Vietnam"],
    "futur": ["Science Fiction", "Dystopia", "Cyberpunk", "Post Apocalyptic", "Space", "Space Opera"],
    "contemporain": ["Contemporary", "Contemporary Romance", "Chick Lit", "Realistic Fiction"],
}

LENGTHS = {
    "indifferent": ("Indifférent", 0, 10**6),
    "court": ("Court (< 200 p.)", 0, 199),
    "moyen": ("Moyen (200-400 p.)", 200, 400),
    "long": ("Long (> 400 p.)", 401, 10**6),
}

# cases rapides « à éviter » -> phrase anglaise ajoutée au texte à éviter
AVOID_QUICK = {
    "Violence": "graphic violence, brutal murders and gore",
    "Romance": "romance and love story",
    "Sexe explicite": "explicit sex scenes and erotica",
    "Horreur": "horror and terrifying monsters",
    "Guerre": "war and battles",
    "Fin triste": "tragic, depressing ending",
    "Magie": "magic, wizards and supernatural powers",
}

# étagères Goodreads de public
JUVENILE_SHELVES = ["Childrens", "Middle Grade", "Picture Books", "Kids", "Juvenile", "Chapter Books"]
YA_SHELVES = ["Young Adult", "Teen", "Young Adult Fantasy", "Young Adult Contemporary"]
ADULT_ONLY_SHELVES = ["Erotica", "Erotic Romance", "BDSM", "Adult"]
NONFICTION_SHELVES = ["Nonfiction", "Biography", "Memoir", "Self Help", "History", "Science",
                      "Business", "Psychology", "Philosophy", "Autobiography", "Cookbooks"]


def fr(table: dict, key: str) -> str:
    v = table[key]
    return v["fr"] if isinstance(v, dict) else v[0]


def en(table: dict, key: str) -> str:
    v = table[key]
    return v["en"] if isinstance(v, dict) else v[1]

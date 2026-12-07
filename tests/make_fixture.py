"""Génère un petit CSV factice au format Zenodo (Best Books Ever) pour les tests.

Les livres sont synthétiques : ils servent uniquement à vérifier que le pipeline
tourne de bout en bout, pas à évaluer la qualité des recommandations.
"""
import random
import sys
from pathlib import Path

import pandas as pd

POOLS = {
    "psych": (["Fiction", "Psychological Thriller", "Literary Fiction", "Contemporary"],
              ["A woman wakes up unable to remember who she really is.",
               "She must face the moral choice between protecting her family and telling the truth.",
               "Haunted by guilt, he questions every relationship he has built.",
               "The novel explores identity, memory and the masks people wear.",
               "Two sisters confront a buried secret that threatens to destroy them.",
               "Each chapter peels back another layer of a fractured mind.",
               "A therapist becomes obsessed with a patient who refuses to speak."]),
    "sf": (["Science Fiction", "Dystopia", "Fiction", "Young Adult"],
           ["In a future society ruled by machines, citizens are monitored every second.",
            "A young rebel discovers the artificial intelligence controlling the city has a conscience.",
            "The colony ship drifts between stars as the crew struggles to survive.",
            "Freedom is forbidden and memories are erased each year.",
            "Technology promised paradise but delivered a cage.",
            "A scientist must decide whether to shut down the network that keeps humanity alive."]),
    "fantasy": (["Fantasy", "Magic", "Fiction", "Adventure", "Young Adult"],
                ["A farm boy learns he carries an ancient magic in his blood.",
                 "Dragons return to the kingdom after a thousand years of silence.",
                 "The quest leads a band of unlikely friends across enchanted forests.",
                 "An evil sorcerer seeks the crown and only a young witch can stop him.",
                 "Prophecies, betrayals and epic battles decide the fate of the realm.",
                 "Friendship and courage are tested in a world of wonder."]),
    "romance": (["Romance", "Contemporary Romance", "Chick Lit", "Fiction"],
                ["She never expected to fall in love with her new neighbor.",
                 "A summer in a small seaside town changes everything for two strangers.",
                 "Their passion is undeniable but their families are rivals.",
                 "A heartwarming love story about second chances.",
                 "He is charming, infuriating and the last man she should want.",
                 "Laughter, tears and a wedding that might not happen."]),
    "crime": (["Mystery", "Thriller", "Crime", "Suspense", "Fiction"],
              ["A detective investigates a series of brutal murders in a quiet town.",
               "The killer leaves a cryptic message at every crime scene.",
               "A fast-paced race against time to find the missing girl.",
               "Justice and revenge blur as the investigation grows darker.",
               "Every suspect is lying and the truth is buried in the past.",
               "A gripping page-turner full of twists."]),
    "hist": (["Historical Fiction", "World War II", "Fiction", "War"],
             ["In occupied France, two sisters choose different paths of resistance.",
              "The war tears families apart and forces impossible choices.",
              "A soldier writes letters home that will never be sent.",
              "Survival in the camps demands courage and sacrifice.",
              "Memories of the war resurface decades later.",
              "A sweeping story of love and loss across a shattered continent."]),
    "classic": (["Classics", "Fiction", "Literature", "Romance", "19th Century"],
                ["In Victorian England, a proud young woman defies the expectations of society.",
                 "Social class and marriage shape every destiny.",
                 "A lyrical portrait of provincial life and quiet ambition.",
                 "The novel is a satire of manners and money.",
                 "A tragic tale of passion, pride and redemption.",
                 "Told with irony and elegance, it remains a timeless masterpiece."]),
    "kids": (["Childrens", "Middle Grade", "Fantasy", "Fiction", "Animals"],
             ["A brave little fox sets out to find her lost family.",
              "Friendship with a talking owl helps a shy girl find her voice.",
              "A funny and gentle adventure through a magical forest.",
              "The animals of the farm must work together to save their home.",
              "A cozy story about kindness and courage."]),
    "horror": (["Horror", "Thriller", "Fiction", "Supernatural", "Ghosts"],
               ["The old house on the hill has been empty for fifty years.",
                "Something in the walls whispers at night.",
                "A family moves in and the terror begins.",
                "Monsters are real and they are hungry.",
                "Fear, madness and gore spread through the small town."]),
}


def make(n_per_pool=12, seed=0) -> pd.DataFrame:
    rnd = random.Random(seed)
    rows, i = [], 0
    for pool, (shelves, sents) in POOLS.items():
        for j in range(n_per_pool):
            desc = " ".join(rnd.sample(sents, k=min(len(sents), 5)))
            desc += " " + " ".join(rnd.sample(sents, k=2))
            sh = shelves[:]
            rnd.shuffle(sh[1:])
            i += 1
            rows.append({
                "bookId": f"{i}.Book_{i}", "title": f"{pool.title()} Book {j + 1}", "series": "",
                "author": f"Author {pool} {j % 5} (Goodreads Author)", "rating": round(rnd.uniform(3, 4.6), 2),
                "description": desc, "language": "English", "isbn": "", "genres": str(sh),
                "characters": "[]", "bookFormat": "Paperback", "edition": "",
                "pages": str(rnd.randint(90, 700)), "publisher": "X",
                "publishDate": f"0{rnd.randint(1, 9)}/1{rnd.randint(0, 9)}/{rnd.randint(0, 19):02d}",
                "firstPublishDate": "", "awards": "[]", "numRatings": rnd.randint(1000, 900000),
                "ratingsByStars": "[]", "likedPercent": 90, "setting": "[]", "coverImg": "",
                "bbeScore": 0, "bbeVotes": 0, "price": "",
            })
    # quelques lignes à rejeter : description courte, doublon, autre langue, non-fiction
    rows.append({**rows[0], "bookId": "x1", "description": "Too short."})
    rows.append({**rows[1]})
    rows.append({**rows[2], "bookId": "x3", "title": "Autre", "language": "Spanish"})
    rows.append({**rows[3], "bookId": "x4", "title": "Essay", "genres": "['Nonfiction', 'History']",
                 "description": rows[3]["description"] + " Essay."})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "tests/fixture_books.csv")
    make().to_csv(out, index=False)
    print(out)

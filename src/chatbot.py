"""Bonus B : assistant de lecture, complémentaire du questionnaire (règles + moteur sémantique, sans IA générative).

Le questionnaire construit un profil complet ; l'assistant ne le refait pas. Son rôle :

1. **Reprendre** le classement produit par le questionnaire (ou l'accueil) et l'expliquer :
   « pourquoi le 2 ? », « de quoi parle le 1 ? », « compare le 1 et le 3 ».
2. **Répondre aux doutes** : « pourquoi pas Dune ? » donne le rang du livre et les critères où il perd.
3. **Ajuster** le profil par petites touches et relancer le moteur : « moins sombre », « plus court »,
   « pas trop violent », « enlève romance », « plus comme le 1 », « d'autres ».
4. **Aider à formuler** une envie quand on part de rien : une phrase suffit pour lancer le moteur ; si la
   demande est vague, le moteur rapproche le message des genres et ambiances du référentiel et propose des pistes.
5. **Reformuler** la demande transmise au moteur et signaler les préférences contradictoires.

Le chatbot ne choisit jamais un livre lui-même : chaque liste vient de Recommender.recommend(), et chaque
explication des scores calculés par le moteur. Les négations (« rien de trop sombre ») sont traitées par règles,
car les embeddings les gèrent mal : elles retirent le critère positif et alimentent la pénalité « à éviter ».
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import replace

import numpy as np

from . import labels
from .backends import cosine
from .engine import CRITERIA_FR, Recommender, UserProfile
from .preprocessing import word_count


def strip_accents(s: str) -> str:
    s = s.replace("’", "'")
    return "".join(c for c in unicodedata.normalize("NFD", s.lower()) if unicodedata.category(c) != "Mn")


# ------------------------------------------------------------------ lexiques (texte sans accents, minuscules)
LEX_GENRES = {
    "psychologique": r"psycholog", "polar_thriller": r"polar|thriller|policier|enquete|detective|roman noir",
    "sf": r"science.?fiction|\bsf\b|dystop|space opera|anticipation", "fantasy": r"fantasy|heroic|dragons?\b|elfes?\b",
    "romance": r"romance|histoire d.amour|romantique", "historique": r"roman historique|historique",
    "horreur": r"horreur|epouvante|faire peur|hante", "aventure": r"aventure",
    "humour": r"humour|\bdrole|comique|satire", "poesie_theatre": r"poesie|poeme|theatre|nouvelles\b",
    "classique": r"classique", "contemporain": r"contemporain|litteraire|literature blanche",
}
LEX_THEMES = {
    "identite": r"identite|quete de soi|qui (il|elle|on) est", "relations": r"relations?\b",
    "famille": r"famil|\bmeres?\b|\bperes?\b|\bfreres?\b|\bsoeurs?\b|\bparents?\b", "amour": r"\bamour|passion amoureuse",
    "amitie": r"amitie|\bamis?\b|\bamies?\b", "dilemmes_moraux": r"\bmoral|dilemme|culpabil|conscience|ethique",
    "deuil": r"\bdeuil|perte d|mort d", "pouvoir": r"(?:le|du|au) pouvoir|politi|ambition", "guerre": r"guerre|soldat",
    "crime_justice": r"\bcrime|justice|meurtre|tueur", "survie": r"\bsurvi", "initiation": r"adolescen|grandir|initiati|passage a l.age",
    "liberte": r"liberte|oppression|totalitaire|dictature|surveillance", "societe": r"societe|classes? sociales?|inegalit",
    "solitude": r"solitude|isolement|tout seul|toute seule", "folie": r"folie|sante mentale|obsession|trauma|\bfou\b",
    "foi": r"religion|\bfoi\b|spiritu|\bdieu", "nature": r"\bnature\b|animaux|\banimal|\bforet",
    "technologie": r"technolog|intelligence artificielle|\bia\b|robot|machines?\b",
    "memoire": r"memoire|souvenir|(?:le|du|son|leur|un) passe\b", "voyage": r"voyage|exploration|explorer",
    "magie": r"\bmagi|sorcier|surnaturel|pouvoirs magiques", "vengeance_trahison": r"vengeance|trahison|trahi",
    "redemption": r"redemption|pardon|seconde chance",
}
LEX_ATMOS = {
    "sombre": r"sombre|\bnoire?\b|glauque", "lumineuse": r"lumineu|optimis|espoir|positi",
    "melancolique": r"melancoli|nostalg|doux.amer|triste", "angoissante": r"angoiss|suspense|tension|haletant|stress",
    "humoristique": r"\bdrole|humour|humoris|\brire\b|\bleger", "romantique": r"romantique", "mysterieuse": r"myster|enigm|secret",
    "epique": r"epique|grandiose", "onirique": r"oniri|\breve|surrealiste", "realiste": r"realis|\bcru\b",
    "reconfortante": r"reconfort|cosy|feel.?good|doudou|qui fait du bien|tendre|doux\b",
}
LEX_STYLES = {
    "premiere_personne": r"premiere personne|narrateur", "dialogues": r"dialogue",
    "poetique": r"poetique|lyrique|belle plume", "epistolaire": r"lettres|epistolaire|journal intime",
    "multi_pov": r"points? de vue|plusieurs narrateurs", "contemplatif": r"descripti|contemplati",
    "satirique": r"ironi|satir", "minimaliste": r"minimalis|epure|sobre", "non_lineaire": r"non.lineaire|flashback",
    "nouvelles": r"nouvelles\b|recueil",
}
LEX_PERIOD = {"antiquite": r"antiquite|antique", "moyen_age": r"moyen.?age|medieval",
              "xix": r"\bxix|19e|dix-neuvieme|victorien", "xx": r"\bxxe|20e|vingtieme|guerre mondiale",
              "futur": r"\bfutur", "contemporain": r"aujourd.hui|de nos jours|actuel|recent"}
# sujets à éviter fréquents -> libellé de AVOID_QUICK (phrase anglaise envoyée au moteur)
LEX_AVOID = {"Violence": r"violen|gore|sanglant|brutal", "Romance": r"romance|histoire d.amour|\bamour|romantique",
             "Sexe explicite": r"\bsexe|erotique|explicite", "Horreur": r"horreur|epouvante|monstre",
             "Guerre": r"guerre|bataille", "Fin triste": r"fin triste|finit mal|tragique|deprim",
             "Magie": r"\bmagi|sorcier"}

# négation : ce qui suit le marqueur est à éviter (« pas trop violent », « rien de trop sombre », « sans romance »)
NEG = re.compile(
    r"\b(?:je n.ai pas envie|j.ai pas envie|je ne veux pas|je ne veux plus|je n.aime pas(?: trop| trop les| les)?|"
    r"j.aime pas(?: trop)?|je deteste|je ne supporte pas|surtout pas|rien de trop|rien(?= d)|pas du tout|pas trop|"
    r"pas tres|pas si|pas|sans|aucune?|(?<!au )moins|evite[rz]?|no|without|not)\b\s*"
    r"(?:(?:de|du|des|la|le|les|trop|un|une)\b\s*|[dl]'\s*)*")
NOT_NEGATION = re.compile(r"^(?:mal|forcement|vraiment|encore|grave|besoin|sur|compris|sais|idee|special|particulier|"
                          r"la peine|que|quoi|ou|comment|pourquoi|doute|hesit|$)")
SPLIT = re.compile(r"[.;!?\n,]| mais | par contre | et (?=pas |sans |rien |surtout |aucun)")
GO = re.compile(r"recommand|propose|vas-y|\bgo\b|c.est tout|resultat|suggere|conseille|lance")
VAGUE = re.compile(r"\b(bon livre|un bon|sympa|interessant|cool|n.importe|je (?:ne )?sais pas|peu importe|un truc|"
                   r"quelque chose|surprend|au hasard|pas d.idee|aucune idee|quoi lire)")
HELP = re.compile(r"^(?:aide|help|\?)$|\baide[- ]moi a utiliser|que (?:peux|sais).tu faire|comment (?:ca marche|t.utiliser)|"
                  r"qu.est.ce que (?:je peux|tu peux)")
RESET = re.compile(r"recommencer|on recommence|reinitialis|repartir de zero|nouvelle recherche")
COMPARE = re.compile(r"compar|difference|lequel|que choisir|entre (?:le )?[1-3] et|\b[1-3] ou (?:le )?[1-3]\b|\bvs\b")
SUMMARY = re.compile(r"de quoi|\bparle|resume|raconte|synopsis|c.est quoi|il s.agit|a propos d|sujet d|histoire d|presente")
SUMMARY_STRONG = re.compile(r"de quoi|resume|raconte|synopsis")
QUESTION = re.compile(r"\?\s*$|^(?:quoi|que|qu.est|quel|quelle|comment|pourquoi|qui|est.ce|c.est quoi|de quoi|combien|ou)\b")
WHY = re.compile(r"pourquoi|explique|detail|justifi|raison|qu.est.ce qui (?:fait|justifie)|"
                 r"comment (?:ca|ce|il|le)\b.*(?:choisi|classe|calcule|retenu)")
WHY_NOT = re.compile(r"pourquoi (?:pas|tu ne (?:proposes|recommandes|mets) pas|n.y a.t.il pas|il n.y a pas)\s+(.+?)\s*\??$"
                     r"|^et\s+(.+?)\s*\?$")
REMOVE = re.compile(r"\b(?:enleve|retire|oublie|supprime|annule)[sz]?\s+(?:le |la |les |l'|mon |ma |mes |aussi )*(.+)")
LIKE_RANK = re.compile(r"(?:comme|proches? d[eu]s?|ressembl\w* a|dans le genre d[eu]) (?:le |la |l')?"
                       r"(?:livre |numero |n.)?([1-3])\b")
LIKE_TITLE = re.compile(r"(?:j.ai (?:adore|aime|beaucoup aime)|des livres comme|un livre comme|comme|dans le style de|"
                        r"proches? de|qui ressemble a)\s+[«\"“']?([^»\"”,.;!?]+?)(?=\s+(?:et|mais|avec|ou|pour)\b|[»\"”,.;!?]|$)",
                        re.I)
ORDINALS = {"premier": 0, "1er": 0, "deuxieme": 1, "second": 1, "troisieme": 2, "dernier": 2}
GENRE_NOUN = {"polar_thriller": "un polar", "sf": "un roman de science-fiction", "fantasy": "un roman de fantasy",
              "romance": "une romance", "historique": "un roman historique", "horreur": "un roman d'horreur",
              "aventure": "un roman d'aventure", "humour": "un roman drôle", "poesie_theatre": "des nouvelles ou de la poésie",
              "classique": "un classique", "contemporain": "un roman contemporain", "psychologique": "un roman psychologique"}
CONFLICTS = [("sombre", "lumineuse"), ("sombre", "reconfortante"), ("angoissante", "reconfortante"),
             ("humoristique", "melancolique")]
KINDS = [("genres", LEX_GENRES, labels.GENRES), ("themes", LEX_THEMES, labels.THEMES),
         ("atmospheres", LEX_ATMOS, labels.ATMOSPHERES), ("styles", LEX_STYLES, labels.STYLES)]


def _match(lex: dict, text: str) -> list[str]:
    return [k for k, pat in lex.items() if re.search(pat, text)]


def _copy(p: UserProfile) -> UserProfile:
    """Copie indépendante : l'assistant ne modifie pas le profil du questionnaire tant qu'il n'a pas relancé le moteur."""
    return replace(p, genres=list(p.genres), themes=list(p.themes), atmospheres=list(p.atmospheres),
                   styles=list(p.styles), avoid_quick=list(p.avoid_quick))


class PreferenceChatbot:
    def __init__(self, rec: Recommender, profile: UserProfile | None = None, result: dict | None = None):
        self.rec = rec
        self.profile = _copy(profile) if profile is not None else UserProfile()
        self.last_result = result if result and result.get("explanations") else None
        self.from_questionnaire = self.last_result is not None
        self.excluded: set[int] = set()
        self.pending: str | None = None     # "vague" | "conflict" | "clarify"
        self.offer: list[str] = []          # pistes proposées par le moteur (réponses rapides)
        self.rich = False                   # True dans Streamlit : les fiches sont affichées par la page
        self.new_result = False             # la dernière réponse contient un nouveau classement
        # « à éviter » : (libellé affiché, texte envoyé au moteur) ; le texte du questionnaire est repris tel quel
        self.avoid_items: list[tuple[str, str]] = [(self.profile.avoid, self.profile.avoid)] if self.profile.avoid else []
        self._desc_len = word_count(self.profile.description)

    # ------------------------------------------------------------ état
    @property
    def avoid_fr(self) -> list[str]:
        return [fr for fr, _ in self.avoid_items] + [q.lower() for q in self.profile.avoid_quick]

    def _sync_avoid(self):
        self.profile.avoid = ", ".join(full for _, full in self.avoid_items)

    def _title(self, i: int) -> str:
        return self.rec.books.at[i, "title"]

    def greeting(self) -> str:
        if self.last_result is not None:
            top = self.last_result["explanations"]
            books = " ; ".join(f"{n}. *{e['title']}*" for n, e in enumerate(top, 1))
            return ("Je reprends le classement de votre questionnaire : " + books + ".\n\n"
                    "Je suis là pour vous aider à choisir et à affiner. Vous pouvez me demander pourquoi un livre a été "
                    "retenu (« pourquoi le 2 ? »), de quoi il parle, comparer deux livres, savoir pourquoi un titre "
                    "n'apparaît pas (« pourquoi pas Dune ? »), ou ajuster la recherche (« moins sombre », "
                    "« pas trop long », « enlève romance », « plus comme le 1 »).")
        return ("Je complète le questionnaire. Dites-moi en une phrase ce que vous avez envie de lire, ou citez un "
                "livre que vous avez aimé : je transmets au moteur, puis on ajuste ensemble. Si vous ne savez pas "
                "trop, dites-le, je vous proposerai des pistes.")

    def help_text(self) -> str:
        return ("Voici ce que je sais faire, toujours en m'appuyant sur le moteur sémantique :\n\n"
                "- **Comprendre un classement** : « pourquoi le 2 ? », « de quoi parle le 1 ? », « compare le 1 et le 3 »\n"
                "- **Lever un doute** : « pourquoi pas *Dune* ? » (rang du livre et critères où il perd)\n"
                "- **Ajuster** : « moins sombre », « plus court », « plus simple », « pas trop violent », « d'autres »\n"
                "- **Corriger le profil** : « enlève romance », « retire le livre de référence »\n"
                "- **Partir d'un livre** : « des livres comme *1984* », « plus comme le 2 »\n"
                "- **Recommencer** : « nouvelle recherche »")

    # ------------------------------------------------------------ analyse d'un message
    def _semantic_labels(self, clause: str, table: dict, thr: float = 0.5) -> list[str]:
        """Correspondance sémantique message -> libellés (modèle multilingue uniquement)."""
        if not self.rec.be.multilingual or word_count(clause) < 2:
            return []
        keys = list(table)
        L = self.rec.be.encode([f"{labels.fr(table, k)}. {labels.en(table, k)}" for k in keys])
        s = cosine(self.rec.be.encode([clause]), L)[0]
        return [keys[i] for i in s.argsort()[::-1][:2] if s[i] >= thr]

    def _negate(self, target: str, found: dict):
        """Une préférence niée : on retire le critère positif et on l'ajoute à « à éviter » si c'est un sujet."""
        p, structural = self.profile, False
        if re.search(r"\blongs?\b|pave|gros livre", target):
            p.length = "moyen"; found["other"].append("longueur moyenne"); structural = True
        if re.search(r"\bcourts?\b", target):
            p.length = "moyen"; found["other"].append("longueur moyenne"); structural = True
        if re.search(r"complique|complexe|difficile|exigeant|dense|prise de tete", target):
            p.complexity = 2; found["other"].append("lecture accessible"); structural = True
        if re.search(r"\bsimple|facile|leger", target) and not _match(LEX_ATMOS, target):
            p.complexity = 4; found["other"].append("lecture plus exigeante"); structural = True
        if re.search(r"\blent", target):
            p.pace = 4; found["other"].append("rythme plus soutenu"); structural = True
        if re.search(r"rapide|haletant", target):
            p.pace = 2; found["other"].append("rythme plus posé"); structural = True

        en_parts, names = [], []
        for kind, lex, table in KINDS:
            for k in _match(lex, target):
                cur = getattr(p, kind)
                if k in cur:
                    setattr(p, kind, [x for x in cur if x != k])
                en_parts.append(labels.en(table, k))
                short = self._short(labels.fr(table, k))
                names.append(f"ambiance {short}" if kind == "atmospheres" else short)
        for k, pat in LEX_AVOID.items():
            if re.search(pat, target):
                en_parts.append(labels.AVOID_QUICK[k])
                names.append(k.lower())
        if structural and not en_parts:
            return
        # libellé lisible pour la reformulation (« ambiance sombre », « violence ») ; sinon le texte de l'utilisateur
        label = " / ".join(dict.fromkeys(names)) if names else re.sub(r"\s+", " ", target).strip()
        if len(label) < 3:
            return
        full = target.strip() + (f" ({'; '.join(dict.fromkeys(en_parts))})" if en_parts else "")
        if label not in [fr for fr, _ in self.avoid_items]:
            self.avoid_items.append((label, full))
            found["avoid_fr"].append(label)
        self._sync_avoid()

    def parse(self, msg: str) -> dict:
        p = self.profile
        found = {"genres": [], "themes": [], "atmospheres": [], "styles": [], "avoid_fr": [], "other": []}
        raw = msg.strip()
        a = strip_accents(raw)

        m = re.search(r"(\d{1,2})\s*ans\b", a)
        if m:
            p.age = int(m.group(1)); found["other"].append(f"âge {p.age} ans")
        m = re.search(r"complex\w*\s*(?:de\s*)?([1-5])\b", a)
        if m:
            p.complexity = int(m.group(1)); found["other"].append(f"complexité {p.complexity}/5")
        per = _match(LEX_PERIOD, a)
        if per:
            p.period = per[0]; found["other"].append(f"époque : {labels.PERIODS[per[0]].lower()}")
        m = LIKE_TITLE.search(raw)
        if m and not re.fullmatch(r"(?:le |la |l')?[1-3]", strip_accents(m.group(1)).strip()):
            cand = m.group(1).strip()
            if len(cand) >= 3 and not any(re.search(pat, strip_accents(cand)) for pat in LEX_GENRES.values()):
                bid = self.rec.find_book(cand)
                if bid is not None:
                    p.liked_book = bid
                    found["other"].append("livre de référence : " +
                                          self.rec.books.loc[self.rec.books["book_id"] == bid, "title"].iloc[0])

        positive_text = []
        for clause in [c.strip() for c in SPLIT.split(raw) if c and c.strip()]:
            ca = strip_accents(clause)
            pos, neg = ca, ""
            for n in NEG.finditer(ca):
                rest = ca[n.end():].strip()
                if rest and not NOT_NEGATION.match(rest):
                    pos, neg = ca[:n.start()].strip(), rest
                    break
            if neg:
                self._negate(neg, found)
            if pos and not re.fullmatch(r"(?:rien|non|aucun|pas vraiment|non merci)", pos):
                if word_count(pos) >= 1 and pos == ca:
                    positive_text.append(clause)          # clause entièrement positive : gardée telle quelle
                elif word_count(pos) >= 2:
                    positive_text.append(pos)
                for kind, lex, table in KINDS:
                    hits = _match(lex, pos)
                    if not hits and self.pending in ("vague", "clarify") and kind in ("genres", "atmospheres"):
                        hits = self._semantic_labels(pos, table)
                    found[kind] += [h for h in hits if h not in found[kind]]
                if re.search(r"rapide|haletant|page.turner|rythme soutenu", pos):
                    p.pace = 5; found["other"].append("rythme rapide")
                if re.search(r"\blent\b|prend son temps", pos):
                    p.pace = 2; found["other"].append("rythme lent")
                if re.search(r"\bcourts?\b|peu de pages", pos):
                    p.length = "court"; found["other"].append("livre court")
                if re.search(r"\blongs?\b|pave|saga", pos):
                    p.length = "long"; found["other"].append("livre long")
                if re.search(r"exigeant|ardu|dense", pos):
                    p.complexity = 5; found["other"].append("lecture exigeante")
                if re.search(r"facile a lire|detente|accessible", pos):
                    p.complexity = 2; found["other"].append("lecture accessible")

        for kind in ["genres", "themes", "atmospheres", "styles"]:
            cur = getattr(p, kind)
            setattr(p, kind, cur + [x for x in found[kind] if x not in cur])
        text = " ".join(positive_text)
        if word_count(text) >= 4 and not GO.search(strip_accents(text)):
            p.description = (p.description + " " + text).strip()
        return found

    # ------------------------------------------------------------ reformulation
    @staticmethod
    def _short(label: str) -> str:
        return label.split(",")[0].split(" / ")[0].lower()

    @staticmethod
    def _join(xs: list[str]) -> str:
        return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " et " + xs[-1]

    def reformulation(self) -> str:
        """La demande reformulée en une phrase, telle qu'elle est transmise au moteur."""
        p, parts = self.profile, []
        if len(p.genres) > 2:
            parts.append("un livre (" + self._join([self._short(labels.fr(labels.GENRES, x)) for x in p.genres])
                         .replace(" et ", " ou ") + ")")
        else:
            g = [GENRE_NOUN.get(x, "un livre") for x in p.genres]
            parts.append(" ou ".join(g) if g else "un livre")
        if p.liked_book is not None:
            parts.append("proche de « " + self.rec.books.loc[self.rec.books["book_id"] == p.liked_book, "title"].iloc[0] + " »")
        if p.atmospheres:
            parts.append("à l'ambiance " + self._join([self._short(labels.fr(labels.ATMOSPHERES, a)) for a in p.atmospheres]))
        if p.themes:
            parts.append("autour " + ("du thème " if len(p.themes) == 1 else "des thèmes ") +
                         self._join([labels.fr(labels.THEMES, t).lower() for t in p.themes]))
        if p.styles:
            parts.append("au style " + self._join([labels.fr(labels.STYLES, x).lower() for x in p.styles]))
        if p.complexity != 3:
            parts.append({1: "très facile à lire", 2: "facile à lire", 4: "plutôt exigeant", 5: "exigeant"}[p.complexity])
        if p.pace != 3:
            parts.append("au rythme " + ("lent" if p.pace < 3 else "rapide"))
        if p.length != "indifferent":
            parts.append({"court": "court", "moyen": "de longueur moyenne", "long": "long"}[p.length])
        if p.period != "indifferent":
            parts.append("situé à l'époque : " + labels.PERIODS[p.period].lower())
        if self.avoid_fr:
            av = self.avoid_fr
            parts.append("sans " + (av[0] if len(av) == 1 else ", ".join(av[:-1]) + " ni " + av[-1]))
        return " ".join(parts)

    def summary(self) -> str:
        p = self.profile
        if not (p.genres or p.themes or p.atmospheres or p.styles or self.avoid_fr or p.liked_book is not None):
            return ""
        return f"Si je reformule : vous cherchez {self.reformulation()}. Corrigez-moi si je me trompe."

    def conflicts(self) -> str | None:
        """Préférences contradictoires (ex. sombre et lumineuse) : on demande de trancher."""
        at = self.profile.atmospheres
        for a, b in CONFLICTS:
            if a in at and b in at:
                fa, fb = self._short(labels.fr(labels.ATMOSPHERES, a)), self._short(labels.fr(labels.ATMOSPHERES, b))
                self.offer, self.pending, self._conflict = [fa.capitalize(), fb.capitalize()], "conflict", (a, b)
                return (f"Vous avez parlé d'une ambiance {fa} et aussi {fb}, ce qui tire dans deux directions. "
                        "Laquelle compte le plus pour vous ?")
        return None

    def clarify_vague(self, msg: str) -> str:
        """Demande trop large : le moteur rapproche le message des genres et ambiances du référentiel."""
        enc = self.rec.be.encode
        q = enc([msg])
        out = []
        for table in (labels.GENRES, labels.ATMOSPHERES):
            keys = list(table)
            sims = cosine(q, enc([f"{labels.fr(table, k)}. {labels.en(table, k)}" for k in keys]))[0]
            out += [labels.fr(table, keys[i]) for i in sims.argsort()[::-1][:2]]
        self.offer, self.pending = [self._short(o).capitalize() for o in out], "vague"
        return ("Votre demande est encore large. En comparant votre message aux descriptions de genres et "
                f"d'ambiances, le moteur le rapproche surtout de : {self._join([self._short(o) for o in out])}. "
                "L'une de ces pistes vous parle ? Vous pouvez aussi me citer un livre que vous avez aimé.")

    def clarify_question(self) -> str:
        """Une seule question, uniquement quand il manque de quoi lancer le moteur."""
        self.pending = "clarify"
        self.offer = ["Un polar sombre", "Une histoire qui fait du bien", "De la fantasy épique", "Je ne sais pas"]
        return ("Pour lancer le moteur, il me faut au moins une envie : un genre, une ambiance, une histoire en "
                "quelques mots, ou un livre que vous avez aimé.")

    def _enough(self) -> bool:
        p = self.profile
        return bool(word_count(p.description) >= 6 or p.genres or p.themes or p.atmospheres or p.liked_book is not None)

    def suggestions(self) -> list[str]:
        """Réponses rapides proposées sous la zone de saisie."""
        if self.offer:
            return self.offer[:4]
        if self.last_result is not None:
            out = ["Pourquoi le 1 ?", "Compare le 1 et le 2", "De quoi parle le 3 ?"]
            out.append("Moins sombre" if "sombre" in self.profile.atmospheres else "Plus court")
            return out + ["D'autres"]
        return ["Je ne sais pas quoi lire", "Un polar sombre dans une petite ville", "Des livres comme 1984",
                "Une histoire qui fait du bien"]

    # ------------------------------------------------------------ appels au moteur
    def recommend_text(self, intro: str = "") -> str:
        r = self.rec.recommend(replace(self.profile), k=3 + len(self.excluded), explain=True)
        keep = [e for e in r["explanations"] if e["book_idx"] not in self.excluded][:3]
        r["explanations"], r["top"] = keep, [e["book_idx"] for e in keep]
        self.last_result, self.new_result = r, True
        self._desc_len = word_count(self.profile.description)
        self.offer, self.pending = [], None
        lines = [x for x in [intro, self.summary()] if x]
        if self.rich:
            lines.append(f"Voici les trois livres que le moteur ({self.rec.backend_name}) classe en tête :")
        else:
            lines.append("Classement du moteur :")
            for n, e in enumerate(keep, 1):
                lines.append(f"{n}. {e['title']}, {e['author']} ({round(e['score'] * 100)} %)")
                lines += [f"   - {l}" for l in e["lines"][:3]]
        return "\n\n".join(lines)

    def _picks(self, a: str) -> list[int]:
        """Rangs (0-2) des livres du classement cités dans le message, dans l'ordre."""
        out = [n for w, n in ORDINALS.items() if re.search(rf"\b{w}\b", a)]
        out += [int(x) - 1 for x in re.findall(r"(?:^|\s|#|n.|le |la )([1-3])\b", a)]
        for n, e in enumerate(self.last_result["explanations"]):
            if len(e["title"]) > 3 and strip_accents(e["title"])[:12] in a:
                out.append(n)
        seen = []
        for n in out:
            if n not in seen and n < len(self.last_result["explanations"]):
                seen.append(n)
        return seen

    def explain_text(self, n: int) -> str:
        """« pourquoi le n ? » : uniquement les scores calculés par le moteur."""
        e = self.last_result["explanations"][n]
        crit = sorted(e["criteria"].items(), key=lambda x: -e["contrib"].get(x[0], 0))
        out = [f"*{e['title']}* obtient {round(e['score'] * 100)} % "
               f"({round(e['semantic'] * 100)} % avant pénalités). Ce qui pèse le plus :", ""]
        out += [f"- {l}" for l in e["lines"]]
        out += ["", "Score par critère, de 0 à 1 : " +
                ", ".join(f"{c.lower()} {v:.2f}".replace(".", ",") for c, v in crit) + "."]
        if e["sentence"]:
            out += ["", f"Passage du synopsis le plus proche de ce que vous avez écrit : « {e['sentence']} »"]
        out += [f"- {x}" for x in e["notes"]]
        return "\n".join(out)

    def summary_text(self, n: int) -> str:
        """« de quoi parle le n ? » : fiche du livre tirée du jeu de référence."""
        e = self.last_result["explanations"][n]
        b = self.rec.books.iloc[e["book_idx"]]
        desc = re.split(r"(?<=[.!?])\s+", str(b["description"]))
        text = ""
        for s in desc:
            if len(text) + len(s) > 480:
                break
            text += (" " if text else "") + s
        facts = [labels.fr(labels.GENRES, b["genre_main"])]
        if b.get("year") and not np.isnan(b["year"]):
            facts.append(str(int(b["year"])))
        if b.get("pages") and not np.isnan(b["pages"]):
            facts.append(f"{int(b['pages'])} pages")
        facts += [f"complexité {b['complexity']}/5", f"rythme {b['pace']}/5"]
        return (f"**{e['title']}**, {e['author']} ({', '.join(facts)})\n\n> {text or str(b['description'])[:480]}\n\n"
                "Le synopsis est en anglais : c'est le texte que le moteur compare à votre profil.")

    def compare_text(self, ns: list[int]) -> str:
        """Comparaison critère par critère, à partir des scores du moteur."""
        ex = self.last_result["explanations"]
        ns = ns if len(ns) >= 2 else list(range(len(ex)))
        sel = [ex[n] for n in ns]
        b = self.rec.books
        crits = list(sel[0]["criteria"])
        head = "| | " + " | ".join(f"{n + 1}. {e['title'][:28]}" for n, e in zip(ns, sel)) + " |"
        rows = [head, "|---" * (len(sel) + 1) + "|"]
        rows.append("| **Score global** | " + " | ".join(f"**{round(e['score'] * 100)} %**" for e in sel) + " |")
        for c in crits:
            vals = [e["criteria"][c] for e in sel]
            best = max(vals)
            rows.append(f"| {c} | " + " | ".join((f"**{v:.2f}**" if v == best and len(set(vals)) > 1 else f"{v:.2f}")
                                                  .replace(".", ",") for v in vals) + " |")
        for col, name in [("pages", "Pages"), ("complexity", "Complexité estimée"), ("pace", "Rythme estimé")]:
            vals = [b.at[e["book_idx"], col] for e in sel]
            rows.append(f"| {name} | " + " | ".join("–" if (isinstance(v, float) and np.isnan(v)) else str(int(v))
                                                     for v in vals) + " |")
        # critère le plus lourd dans le score de l'utilisateur -> conseil
        w = self.last_result["weights"]
        main = max(w, key=w.get)
        main_fr = CRITERIA_FR.get(main, main)
        best_n = max(zip(ns, sel), key=lambda x: x[1]["criteria"].get(main_fr, 0))[0]
        wins = []
        for n, e in zip(ns, sel):
            ahead = [c.lower() for c in crits if e["criteria"][c] == max(o["criteria"][c] for o in sel)
                     and len({o["criteria"][c] for o in sel}) > 1]
            if ahead:
                wins.append(f"le {n + 1} l'emporte sur {self._join(ahead)}")
        out = "\n".join(rows) + "\n\n"
        if wins:
            out += self._join(wins).capitalize() + ". "
        out += (f"Le critère qui pèse le plus dans votre profil est « {main_fr.lower()} » (poids {w[main]:g}) : "
                f"sur ce point, le {best_n + 1} est le plus proche de ce que vous cherchez.")
        return out

    def whynot_text(self, title: str) -> str:
        """« pourquoi pas X ? » : rang du livre dans le classement et critères où il perd face au top 3."""
        bid = self.rec.find_book(title)
        if bid is None:
            return f"Je ne trouve pas « {title} » dans le catalogue de {len(self.rec.books)} livres."
        b, r = self.rec.books, self.last_result
        i = int(np.where(b["book_id"] == bid)[0][0])
        t = b.at[i, "title"]
        if i in r["top"]:
            return f"*{t}* fait déjà partie de vos trois livres."
        if r["total"][i] < 0:
            if self.profile.liked_book == bid:
                return f"*{t}* est votre livre de référence : il est exclu pour ne pas vous le reproposer."
            return (f"*{t}* est exclu par le filtre d'âge (public : {b.at[i, 'public'].lower()}), d'après l'âge "
                    "indiqué dans votre profil.")
        rank = int(np.where(r["ranking"] == i)[0][0]) + 1 if i in set(r["ranking"].tolist()) else None
        top = r["top"]
        fmt_n = lambda x: f"{x:,}".replace(",", " ")
        lines = [f"*{t}* est classé **{fmt_n(rank)}e** sur {fmt_n(len(r['ranking']))} (score {round(r['total'][i] * 100)} %, "
                 f"contre {round(r['total'][top[-1]] * 100)} % pour le 3e livre)."]
        if any(b.at[j, "author"] == b.at[i, "author"] for j in top):
            lines.append("Un autre livre du même auteur est déjà dans le top 3, et je n'en garde qu'un par auteur.")
        gaps = []
        for k, s in r["scores"].items():
            if k == "avoid" or k not in r["weights"]:
                continue
            mean_top = float(np.mean([s[j] for j in top]))
            gaps.append((r["weights"][k] * (mean_top - s[i]), CRITERIA_FR.get(k, k), s[i], mean_top))
        gaps = [g for g in sorted(gaps, reverse=True) if g[0] > 0.02][:3]
        if gaps:
            lines.append("Ce qui lui manque surtout par rapport au top 3 : " +
                         "; ".join(f"{c.lower()} ({v:.2f} contre {m:.2f})".replace(".", ",") for _, c, v, m in gaps) + ".")
        if r["penalty"][i] > 0:
            lines.append(f"Il est aussi pénalisé car il contient une partie de ce que vous voulez éviter (−{r['penalty'][i]:.2f}).".replace(".", ",", 1))
        if r["malus_period"][i] + r["malus_length"][i] > 0:
            lines.append("Son époque ou sa longueur ne correspondent pas à vos choix.")
        lines.append(f"Pour partir de ce livre, écrivez « des livres comme {t} ».")
        return "\n\n".join(lines)

    def more_like(self, n: int) -> str:
        """« Plus comme le n » : le livre devient la référence « livre aimé » du profil."""
        e = self.last_result["explanations"][n]
        self.profile.liked_book = self.rec.books.iloc[e["book_idx"]]["book_id"]
        self.excluded.update(x["book_idx"] for x in self.last_result["explanations"])
        return self.recommend_text(f"Je prends *{e['title']}* comme livre de référence : le moteur cherche les livres "
                                   "les plus proches (synopsis, thèmes, ambiance et genre), en gardant vos autres critères.")

    def remove(self, target: str) -> str | None:
        """« enlève romance » : retire un critère du profil. Renvoie None si rien ne correspond."""
        p, removed = self.profile, []
        t = target.strip(" .!?")
        for kind, lex, table in KINDS:
            hits = [k for k in _match(lex, t) if k in getattr(p, kind)]
            hits += [k for k in getattr(p, kind)
                     if len(t) >= 3 and self._short(strip_accents(labels.fr(table, k))).startswith(t)]
            for k in dict.fromkeys(hits):
                setattr(p, kind, [x for x in getattr(p, kind) if x != k])
                removed.append(self._short(labels.fr(table, k)))
        keep = [(fr, full) for fr, full in self.avoid_items if len(t) < 3 or t not in strip_accents(fr)]
        if len(keep) < len(self.avoid_items):
            removed.append("« " + ", ".join(fr for fr, _ in self.avoid_items if (fr, _) not in keep) + " » des choses à éviter")
            self.avoid_items = keep
            self._sync_avoid()
        q = [x for x in p.avoid_quick if len(t) >= 3 and strip_accents(x).startswith(t)]
        if q:
            p.avoid_quick = [x for x in p.avoid_quick if x not in q]; removed.append(" ".join(q).lower() + " (à éviter)")
        if re.search(r"livre|reference", t) and p.liked_book is not None:
            p.liked_book = None; removed.append("le livre de référence")
        if re.search(r"epoque|periode", t) and p.period != "indifferent":
            p.period = "indifferent"; removed.append("l'époque")
        if re.search(r"longueur|court|long", t) and p.length != "indifferent":
            p.length = "indifferent"; removed.append("la longueur")
        if not removed:
            return None
        return f"J'ai retiré {self._join(removed)}."

    def refine(self, a: str) -> bool:
        """Ajustements directs après un classement (les « moins X » passent par la négation)."""
        p, changed = self.profile, False
        rules = [(r"plus (?:leger|gai|lumineux|joyeux|positif)",
                  lambda: setattr(p, "atmospheres", [x for x in p.atmospheres if x != "sombre"] + ["lumineuse"])),
                 (r"plus sombre", lambda: setattr(p, "atmospheres", [x for x in p.atmospheres if x != "lumineuse"] + ["sombre"])),
                 (r"plus (?:simple|facile|accessible)", lambda: setattr(p, "complexity", max(1, min(p.complexity, 3) - 1))),
                 (r"plus (?:exigeant|complexe|ambitieux)", lambda: setattr(p, "complexity", min(5, max(p.complexity, 3) + 1))),
                 (r"plus (?:rapide|nerveux)|plus de rythme", lambda: setattr(p, "pace", 5)),
                 (r"plus lent|plus pose", lambda: setattr(p, "pace", 2)),
                 (r"plus court", lambda: setattr(p, "length", "court")),
                 (r"plus long", lambda: setattr(p, "length", "long")),
                 (r"^(?:d.)?autres?\b|^encore\b|^suivants?\b|d.autres (?:livres|propositions|idees)|montre.moi d.autres",
                  lambda: self.excluded.update(self.last_result["top"]))]
        for pat, fn in rules:
            if re.search(pat, a):
                fn(); changed = True
        return changed

    # ------------------------------------------------------------ dialogue
    def reset(self):
        self.__init__(self.rec)

    def reply(self, msg: str) -> str:
        self.new_result = False
        a = strip_accents(msg).strip()
        if RESET.search(a):
            rich = self.rich
            self.reset(); self.rich = rich
            return "C'est reparti de zéro.\n\n" + self.greeting()
        if HELP.search(a):
            return self.help_text()

        has_result = self.last_result is not None and bool(self.last_result["explanations"])
        if has_result:
            picks = self._picks(a)
            if COMPARE.search(a) and (len(picks) != 1 or "lequel" in a):
                return self.compare_text(picks)
            if SUMMARY.search(a) and picks and not WHY.search(a):
                return self.summary_text(picks[0])
            if SUMMARY_STRONG.search(a) and not picks:
                return "De quel livre ? Écrivez par exemple « de quoi parle le 2 ? »."
            m = LIKE_RANK.search(a)
            if m:
                return self.more_like(int(m.group(1)) - 1)
            explicit = re.search(r"pourquoi (?:pas|tu ne|n.y a|il n.y a)", a)
            m = WHY_NOT.search(msg.strip().lower()) if explicit or re.match(r"et\s", a) else None
            if m:
                title = (m.group(1) or m.group(2) or "").strip(" «»\"'?*")
                # « et Dune ? » n'est une question sur un livre que si le titre existe dans le catalogue
                if not re.fullmatch(r"(?:le |la )?[1-3]", strip_accents(title)) and \
                        (explicit or self.rec.find_book(title) is not None):
                    return self.whynot_text(title)
            if WHY.search(a):
                return self.explain_text(picks[0]) if picks else "De quel livre parlez-vous ? Écrivez par exemple « pourquoi le 2 ? »."
            if picks and word_count(a) <= 3:                # « le 2 ? », « et le 3 » : on explique ce livre
                return self.explain_text(picks[0])
            m = REMOVE.search(a)
            if m:
                done = self.remove(m.group(1))
                if done is None:
                    return f"Je ne trouve pas « {m.group(1).strip()} » dans votre profil."
                return self.recommend_text(done + " Je relance le moteur.")
            if self.refine(a):
                return self.recommend_text("Noté, je relance le moteur avec ce changement.")

        if self.pending == "conflict":
            keep = next((k for k in self._conflict if strip_accents(labels.fr(labels.ATMOSPHERES, k))[:5] in a), None)
            if keep:
                drop = [k for k in self._conflict if k != keep][0]
                self.profile.atmospheres = [x for x in self.profile.atmospheres if x != drop]
                self.offer, self.pending = [], None
                ok = f"D'accord, je garde l'ambiance {self._short(labels.fr(labels.ATMOSPHERES, keep))}."
                return ok + "\n\n" + (self.conflicts() or self.recommend_text())

        desc_before = self.profile.description
        found = self.parse(msg)
        if has_result and (QUESTION.search(a) or self._picks(a)):
            self.profile.description = desc_before
        understood = any(found[k] for k in found) or word_count(self.profile.description) > word_count(desc_before)
        ack = []
        if found["avoid_fr"]:
            ack.append(f"Compris, j'éviterai : {self._join(found['avoid_fr'])}.")
        structural = [x for x in found["other"] if not x.startswith("livre de référence")]
        if structural:
            ack.append("Noté : " + ", ".join(dict.fromkeys(structural)) + ".")
        intro = " ".join(ack)

        if not has_result:
            if not any(found[k] for k in ("genres", "themes", "atmospheres", "styles")) and VAGUE.search(a) \
                    and self.profile.liked_book is None and self.rec.be.multilingual:
                self.profile.description = desc_before     # un message vague n'apporte rien à la description
                return self.clarify_vague(msg)
            c = self.conflicts()
            if c:
                return "\n\n".join(x for x in [intro, c] if x)
            if self._enough():
                return self.recommend_text(intro)
            if not understood and self.pending != "clarify":
                return ("Je n'ai pas bien compris. " + self.clarify_question())
            return "\n\n".join(x for x in [intro, self.clarify_question()] if x)

        if not understood:
            if GO.search(a):
                return self.recommend_text()
            ns = self._picks(a)
            if ns:                                           # question sur un livre, mal formulée : on propose
                n = ns[0] + 1
                self.offer = [f"Pourquoi le {n} ?", f"De quoi parle le {n} ?", f"Plus comme le {n}",
                              "Compare les trois"]
                return (f"Je ne suis pas sûr de ce que vous voulez savoir sur le livre {n}. Je peux expliquer "
                        "pourquoi le moteur l'a choisi, le résumer, chercher des livres proches, ou le comparer aux autres.")
            if QUESTION.search(a):
                return ("Je n'ai pas compris la question. " + self.help_text())
            return ("Je n'ai rien trouvé à changer dans ce message. Écrivez « aide » pour voir ce que je sais faire, "
                    "ou par exemple « moins sombre », « pas trop long », « pourquoi pas *Dune* ? ».")
        self.offer = []
        c = self.conflicts()
        if c:
            return "\n\n".join(x for x in [intro, c] if x)
        return self.recommend_text((intro + " " if intro else "") + "J'ajoute ça à votre profil et je relance le moteur.")


if __name__ == "__main__":     # test en console
    import sys
    bot = PreferenceChatbot(Recommender(sys.argv[1] if len(sys.argv) > 1 else "sbert"))
    print("Bot : " + bot.greeting())
    while True:
        try:
            m = input("Vous : ")
        except EOFError:
            break
        print("Bot :", bot.reply(m))

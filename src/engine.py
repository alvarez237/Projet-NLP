"""Moteur de recommandation : scoring sémantique (Exigence 4) et top 3 expliqué (Exigence 5).

Formule (tous les scores s_k sont ramenés dans [0, 1]) :

    S_sem(b) = Σ_k w_k · s_k(b) / Σ_k w_k        k ∈ critères renseignés par l'utilisateur
    S(b)     = S_sem(b)
               − w6 · max(0, s_éviter(b) − τ) / (1 − τ)       pénalité « à éviter »
               − δ_période · [période connue et différente]   filtre souple
               − δ_longueur · [hors de la tranche de pages]   filtre souple
    Filtres durs : âge (public), livre aimé exclu.

    s_description = cos(u_desc, synopsis)          normalisé min-max robuste (P1-P99)
    s_livre_aimé  = cos(synopsis_ref, synopsis)    idem
    s_thèmes      = moyenne des rangs centiles du livre pour chaque thème choisi
                    (+ similarité du champ « autre thème » si rempli)
    s_atmosphère, s_style : même principe que les thèmes
    s_genre       = max_{u ∈ genres choisis} max_g A[u,g] · G[b,g]
                    G = 0,6 · étagères Goodreads + 0,4 · zero-shot ; A = affinité entre genres
    s_complexité  = 1 − |u − l| / 4  ;  s_rythme = 1 − |u − l| / 4
"""
from __future__ import annotations

import pickle
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd
from scipy import sparse

from . import config, labels
from .backends import Backend, cosine, l2_normalize
from .indexing import load_matrix, pct_rank
from .preprocessing import clean_text, detect_language, word_count

CRITERIA_FR = {
    "description": "Description libre", "liked_book": "Livre aimé", "themes": "Thèmes",
    "atmosphere": "Atmosphère", "style": "Style narratif", "genre": "Genre",
    "complexity": "Complexité", "pace": "Rythme",
}


@dataclass
class UserProfile:
    description: str = ""
    liked_book: int | None = None          # book_id
    genres: list[str] = field(default_factory=list)
    themes: list[str] = field(default_factory=list)
    themes_other: str = ""
    atmospheres: list[str] = field(default_factory=list)
    period: str = "indifferent"
    styles: list[str] = field(default_factory=list)
    complexity: int = 3
    pace: int = 3
    imp_themes: int = 3
    imp_style: int = 3
    imp_atmosphere: int = 3
    avoid: str = ""
    avoid_quick: list[str] = field(default_factory=list)
    age: int = 25
    length: str = "indifferent"

    def to_dict(self):
        return asdict(self)

    def avoid_text(self) -> str:
        parts = [clean_text(self.avoid)] + [labels.AVOID_QUICK[q] for q in self.avoid_quick
                                            if q in labels.AVOID_QUICK]
        return ", ".join(p for p in parts if p)


NEUTRAL_LEVEL = 3   # valeur des échelles complexité / rythme qui signifie « sans préférence »


def robust_minmax(x: np.ndarray, mask: np.ndarray | None = None, upper: float = 99) -> np.ndarray:
    """Min-max borné en bas au 1er centile (écarte les valeurs aberrantes basses).

    `upper=100` garde le maximum comme borne haute : à utiliser pour les similarités de classement
    (description, livre aimé). Avec P99, les ~1 % de synopsis les plus proches valaient tous 1,0 et
    devenaient ex aequo ; leur ordre était alors décidé par des critères secondaires.
    """
    ref = x[mask] if mask is not None and mask.any() else x
    lo, hi = np.percentile(ref, 1), np.percentile(ref, upper)
    if hi - lo < 1e-9:
        return np.zeros_like(x)
    return np.clip((x - lo) / (hi - lo), 0, 1)


def level(s: float) -> str:
    return "très proche" if s >= 0.8 else "proche" if s >= 0.6 else "partiellement proche"


def fmt(x: float) -> str:
    return f"{x:.2f}".replace(".", ",")


class Recommender:
    def __init__(self, backend: str = config.DEFAULT_BACKEND, weights=None, thresholds=None):
        self.backend_name = backend
        self.weights = {**config.DEFAULT_WEIGHTS, **(weights or {})}
        self.th = {**config.THRESHOLDS, **(thresholds or {})}
        d = config.ARTIFACTS / backend
        self.books = pd.read_parquet(config.BOOKS_PARQUET)
        self.be = Backend.load(backend, d)
        self.E = load_matrix(d / "desc")
        self.S = load_matrix(d / "sent")
        self.sent = pd.read_parquet(d / "sentences.parquet")
        z = np.load(d / "labels.npz")
        self.raw = {k: z[f"{k}_raw"] for k in ["themes", "atmospheres", "styles", "genres"]}
        self.keys = {k: list(z[f"{k}_keys"]) for k in ["themes", "atmospheres", "styles", "genres"]}
        self.pct = {k: pct_rank(v) for k, v in self.raw.items()}
        m = np.load(d / "map.npz")
        self.coords, self.clusters = m["coords"], m["clusters"]
        with open(d / "reducer.pkl", "rb") as f:
            self.reducers = pickle.load(f)

        # genres du livre : étagères Goodreads (60 %) + zero-shot (40 %)
        gk = self.keys["genres"]
        shelf = self.books[[f"g_{k}" for k in gk]].to_numpy(dtype=np.float32)
        self.G = 0.6 * shelf + 0.4 * self.pct["genres"]
        A = z["genre_affinity"].copy()
        off = A[~np.eye(len(A), dtype=bool)]
        A = np.clip((A - off.min()) / max(1e-9, off.max() - off.min()), 0, 1) * 0.7
        np.fill_diagonal(A, 1.0)
        self.A = A
        # profils pour comparer deux livres entre eux (critère « livre aimé ») : rangs centiles zero-shot
        # et genres, centrés pour que le cosinus mesure des ressemblances et non le niveau moyen
        Lp = np.hstack([self.pct["themes"], self.pct["atmospheres"], self.pct["styles"]]) - 0.5
        self.label_profile = l2_normalize(Lp.astype(np.float32))
        self.genre_profile = l2_normalize((self.G - self.G.mean(axis=0)).astype(np.float32))
        # styles confirmés par les étagères
        sk = self.keys["styles"]
        self.style_shelf = np.zeros((len(self.books), len(sk)), dtype=np.float32)
        for j, k in enumerate(sk):
            sh = set(labels.STYLE_SHELVES.get(k, []))
            if sh:
                self.style_shelf[:, j] = self.books["shelves"].map(lambda s: bool(sh & set(s[:10])))
        self.title_index = {t.lower(): i for i, t in enumerate(self.books["title"])}

    def without_shelves(self) -> "Recommender":
        """Copie du moteur qui n'utilise aucune étagère Goodreads : genre et style viennent uniquement du
        zero-shot sur les synopsis. Sert à une évaluation non circulaire, puisque la vérité terrain de
        l'évaluation est elle-même construite à partir des étagères."""
        import copy
        r = copy.copy(self)
        r.G = self.pct["genres"].astype(np.float32)
        r.style_shelf = np.zeros_like(self.style_shelf)
        r.genre_profile = l2_normalize((r.G - r.G.mean(axis=0)).astype(np.float32))
        return r

    # ------------------------------------------------------------ utilitaires
    def encode(self, text: str):
        return self.be.encode([text])

    def sims(self, text: str) -> np.ndarray:
        return cosine(self.encode(text), self.E)[0]

    def find_book(self, title: str) -> int | None:
        if not title:
            return None
        t = title.lower().strip()
        if t in self.title_index:
            return int(self.books.loc[self.title_index[t], "book_id"])
        hits = self.books[self.books["title"].str.lower().str.contains(t, regex=False)]
        return int(hits.sort_values("numRatings", ascending=False)["book_id"].iloc[0]) if len(hits) else None

    def _label_score(self, kind: str, chosen: list[str]):
        if not chosen:
            return None, {}
        idx = [self.keys[kind].index(c) for c in chosen if c in self.keys[kind]]
        if not idx:
            return None, {}
        P = self.pct[kind][:, idx]
        if kind == "styles":
            P = np.maximum(P, self.style_shelf[:, idx])
        return P.mean(axis=1), {self.keys[kind][j]: P[:, n] for n, j in enumerate(idx)}

    # --------------------------------------------------------------- scoring
    def score(self, p: UserProfile) -> dict:
        b, n, w = self.books, len(self.books), self.weights
        mask = np.ones(n, dtype=bool)
        if p.age < 13:
            mask &= (b["public"] == "Jeunesse").to_numpy()
        elif p.age < 18:
            mask &= b["public"].isin(["Jeunesse", "Young Adult"]).to_numpy()
        if p.liked_book is not None:
            mask &= (b["book_id"] != p.liked_book).to_numpy()

        s, wt, raw, detail = {}, {}, {}, {}
        if word_count(p.description) >= 3:
            raw["description"] = self.sims(p.description)
            s["description"], wt["description"] = robust_minmax(raw["description"], mask, upper=100), w["description"]
        if p.liked_book is not None:
            ref = int(np.where(b["book_id"] == p.liked_book)[0][0])
            raw["liked_book"] = cosine(self.E[ref:ref + 1], self.E)[0]          # synopsis contre synopsis
            raw["liked_labels"] = self.label_profile @ self.label_profile[ref]   # thèmes, atmosphère, style
            raw["liked_genre"] = self.genre_profile @ self.genre_profile[ref]    # genre
            mix = config.LIKED_BOOK_MIX
            combined = (mix["synopsis"] * raw["liked_book"] + mix["labels"] * raw["liked_labels"]
                        + mix["genre"] * raw["liked_genre"])
            s["liked_book"], wt["liked_book"] = robust_minmax(combined, mask, upper=100), w["liked_book"]

        th, detail["themes"] = self._label_score("themes", p.themes)
        if p.themes_other.strip():
            other = robust_minmax(self.sims(p.themes_other), mask, upper=100)
            detail["themes"]["autre : " + p.themes_other.strip()] = other
            th = other if th is None else (th * len(p.themes) + other) / (len(p.themes) + 1)
        if th is not None:
            s["themes"], wt["themes"] = th, float(p.imp_themes)
        at, detail["atmospheres"] = self._label_score("atmospheres", p.atmospheres)
        if at is not None:
            s["atmosphere"], wt["atmosphere"] = at, float(p.imp_atmosphere)
        st, detail["styles"] = self._label_score("styles", p.styles)
        if st is not None:
            s["style"], wt["style"] = st, float(p.imp_style)

        if p.genres:
            gi = [self.keys["genres"].index(g) for g in p.genres if g in self.keys["genres"]]
            M = np.stack([self.G * self.A[u][None, :] for u in gi])   # (u, livres, genres)
            s["genre"] = M.max(axis=2).max(axis=0)
            wt["genre"] = w["genre"]
            best = M.max(axis=0).argmax(axis=1)
            detail["genre_best"] = np.array(self.keys["genres"])[best]

        # 3 = « sans préférence » : le critère n'entre pas dans le score (sinon il départage des livres
        # sur une valeur que l'utilisateur n'a pas choisie)
        if p.complexity != NEUTRAL_LEVEL:
            s["complexity"] = 1 - np.abs(p.complexity - b["complexity"].to_numpy()) / 4
            wt["complexity"] = w["complexity"]
        if p.pace != NEUTRAL_LEVEL:
            s["pace"] = 1 - np.abs(p.pace - b["pace"].to_numpy()) / 4
            wt["pace"] = w["pace"]

        W = sum(wt.values())
        sem = sum(wt[k] * s[k] for k in s) / W
        contrib = {k: wt[k] * s[k] / W for k in s}

        penalty = np.zeros(n)
        avoid = p.avoid_text()
        if avoid:
            raw["avoid"] = self.sims(avoid)
            sa = robust_minmax(raw["avoid"], mask)
            tau = self.th["avoid_tau"]
            penalty = w["avoid"] * np.clip(sa - tau, 0, None) / (1 - tau)
            s["avoid"] = sa
        malus_p = np.zeros(n)
        if p.period != "indifferent":
            bp = b["period"].to_numpy()
            malus_p = np.where((bp != "inconnu") & (bp != p.period), self.th["period_malus"], 0.0)
        malus_l = np.zeros(n)
        if p.length != "indifferent":
            _, lo, hi = labels.LENGTHS[p.length]
            pg = b["pages"].to_numpy()
            malus_l = np.where((pg < lo) | (pg > hi), self.th["length_malus"], 0.0)

        total = np.clip(sem - penalty - malus_p - malus_l, 0, 1)
        total = np.where(mask, total, -1.0)
        return dict(total=total, semantic=sem, scores=s, weights=wt, contrib=contrib, raw=raw,
                    detail=detail, penalty=penalty, malus_period=malus_p, malus_length=malus_l,
                    mask=mask)

    # ------------------------------------------------------- recommandation
    def recommend(self, p: UserProfile, k: int = config.TOP_K, explain: bool = True) -> dict:
        r = self.score(p)
        order = np.argsort(-r["total"])
        picked, authors = [], set()
        for i in order:
            if r["total"][i] < 0:
                break
            a = self.books.at[i, "author"]
            if config.ONE_BOOK_PER_AUTHOR and a in authors:
                continue
            picked.append(int(i))
            authors.add(a)
            if len(picked) == k:
                break
        r["top"] = picked
        r["ranking"] = order[r["total"][order] >= 0]
        r["profile"] = p
        r["warnings"] = self._warnings(p)
        if explain:
            r["explanations"] = [self.explain(i, r, p) for i in picked]
        r["by_genre"] = self.aggregate_by_genre(r)
        return r

    def _warnings(self, p):
        out = []
        if p.description and not self.be.multilingual:
            lang = detect_language(p.description)
            if lang not in ("en", "unknown"):
                out.append(f"Texte détecté en « {lang} » : le modèle {self.backend_name} est entraîné "
                           "sur des synopsis anglais et compare mal les autres langues.")
        if word_count(p.description) < 20:
            out.append("Description courte (< 20 mots) : la similarité sémantique sera moins fiable.")
        return out

    def aggregate_by_genre(self, r, top_n=5) -> pd.DataFrame:
        """Score d'affinité par genre = moyenne des 5 meilleurs livres du genre."""
        df = pd.DataFrame({"genre": self.books["genre_main"], "score": r["total"]})
        df = df[df["score"] >= 0]
        agg = df.groupby("genre")["score"].apply(lambda x: x.nlargest(top_n).mean()).reset_index()
        agg["genre_fr"] = agg["genre"].map(lambda g: labels.fr(labels.GENRES, g))
        return agg.sort_values("score", ascending=False)

    def best_sentence(self, i: int, text: str):
        rows = np.where(self.sent["book_idx"].to_numpy() == i)[0]
        if not len(rows) or not text:
            return None, 0.0
        sims = cosine(self.encode(text), self.S[rows])[0]
        j = int(np.argmax(sims))
        return self.sent["sentence"].iloc[rows[j]], float(sims[j])

    def user_point(self, p: UserProfile):
        """Position de l'utilisateur sur la carte 2D (texte libre + thèmes)."""
        txt = " ".join([p.description, p.themes_other] +
                       [labels.en(labels.THEMES, t) for t in p.themes] +
                       [labels.en(labels.ATMOSPHERES, a) for a in p.atmospheres]).strip()
        if not txt:
            return None
        v = self.encode(txt)
        pre, red = self.reducers
        X = pre.transform(v) if pre is not None else (v.toarray() if sparse.issparse(v) else v)
        try:
            return red.transform(X)[0]
        except Exception:
            return None

    # ------------------------------------------------------------ explication
    def explain(self, i: int, r: dict, p: UserProfile) -> dict:
        book = self.books.iloc[i]
        th = self.th["label_match"]
        contrib = sorted(((k, v[i]) for k, v in r["contrib"].items()), key=lambda x: -x[1])
        main = [k for k, _ in contrib[:3]]
        lines = []
        for k in main:
            sc = r["scores"][k][i]
            if k == "description":
                pct = (r["raw"]["description"] > r["raw"]["description"][i]).mean()
                lines.append(f"Synopsis {level(sc)} de votre description "
                             f"(cosinus {fmt(r['raw']['description'][i])}, top {max(1, round(pct * 100))} % du catalogue).")
            elif k == "liked_book":
                ref = self.books.loc[self.books['book_id'] == p.liked_book, 'title'].iloc[0]
                lines.append(f"{level(sc).capitalize()} de « {ref} » : synopsis (cosinus {fmt(r['raw']['liked_book'][i])}), "
                             f"thèmes et ambiance ({fmt(r['raw']['liked_labels'][i])}), genre ({fmt(r['raw']['liked_genre'][i])}).")
            elif k == "themes":
                hits = [(lab, v[i]) for lab, v in r["detail"]["themes"].items() if v[i] >= th]
                names = ", ".join(f"{labels.fr(labels.THEMES, t) if t in labels.THEMES else t} ({fmt(v)})"
                                  for t, v in sorted(hits, key=lambda x: -x[1]))
                lines.append(f"Traite de vos thèmes : {names}." if hits else
                             f"Thèmes {level(sc)} de vos choix (score {fmt(sc)}).")
            elif k == "atmosphere":
                hits = [(a, v[i]) for a, v in r["detail"]["atmospheres"].items() if v[i] >= th]
                names = ", ".join(f"{labels.fr(labels.ATMOSPHERES, a).lower()} ({fmt(v)})" for a, v in hits)
                lines.append(f"Atmosphère {names}." if hits else f"Atmosphère {level(sc)} de vos choix ({fmt(sc)}).")
            elif k == "style":
                hits = [(a, v[i]) for a, v in r["detail"]["styles"].items() if v[i] >= th]
                names = ", ".join(f"{labels.fr(labels.STYLES, a).lower()} ({fmt(v)})" for a, v in hits)
                lines.append(f"Style : {names}." if hits else f"Style {level(sc)} de vos préférences ({fmt(sc)}).")
            elif k == "genre":
                g = r["detail"]["genre_best"][i]
                gfr = labels.fr(labels.GENRES, g)
                lines.append(f"Genre {gfr} : correspond à votre choix ({fmt(sc)})." if g in p.genres
                             else f"Genre {gfr}, apparenté à vos genres (affinité {fmt(sc)}).")
            elif k == "complexity":
                lines.append(f"Complexité estimée {book['complexity']}/5 pour {p.complexity}/5 souhaité.")
            elif k == "pace":
                lines.append(f"Rythme estimé {book['pace']}/5 pour {p.pace}/5 souhaité.")
        sentence, ssim = self.best_sentence(i, p.description)
        notes = []
        if r["penalty"][i] > 0:
            notes.append(f"Contient en partie des éléments à éviter (pénalité −{fmt(r['penalty'][i])}).")
        if r["malus_period"][i] > 0:
            notes.append(f"Période ({labels.PERIODS.get(book['period'], book['period'])}) différente de votre choix.")
        if r["malus_length"][i] > 0:
            notes.append(f"Longueur ({int(book['pages'])} p.) hors de la tranche souhaitée.")
        weak = r["total"][i] < self.th["min_display_score"]
        return {
            "book_idx": i, "title": book["title"], "author": book["author"],
            "score": float(r["total"][i]), "semantic": float(r["semantic"][i]),
            "criteria": {CRITERIA_FR[k]: float(r["scores"][k][i]) for k in r["contrib"]},
            "contrib": {CRITERIA_FR[k]: float(v) for k, v in contrib},
            "main_criteria": [CRITERIA_FR[k] for k in main],
            "lines": lines, "sentence": sentence, "sentence_sim": ssim, "notes": notes, "weak": weak,
            "summary": (f"Recommandé à {round(r['total'][i] * 100)} % : " +
                        " ".join(lines[:2]) + (" Correspondance faible." if weak else "")),
        }

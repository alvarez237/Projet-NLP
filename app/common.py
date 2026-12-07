"""Éléments partagés par les pages Streamlit : identité visuelle « Marque-page », fiches livres."""
import html
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import config, labels  # noqa: E402
from src.engine import Recommender, UserProfile  # noqa: E402

APP_DIR = Path(__file__).resolve().parent
BACKEND_FR = {"sbert": "SBERT multilingue", "fasttext": "fastText",
              "word2vec": "Word2Vec", "tfidf": "TF-IDF (référence)"}

# palette volontairement réduite : papier, encre et un seul accent
ACCENT = "#1e4d45"
CRIT_ICONS = {"Description libre": "edit_note", "Livre aimé": "favorite", "Thèmes": "category",
              "Atmosphère": "cloud", "Style": "draw", "Genre": "local_library",
              "Complexité": "psychology", "Rythme": "speed"}

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Material+Symbols+Rounded:opsz,wght,FILL,GRAD@20..48,300..600,0..1,0&display=block');
@import url('https://fonts.googleapis.com/css2?family=Courier+Prime:wght@400;700&display=swap');
:root { --paper:#f6f1e7; --card:#fffdf8; --ink:#1f2a2e; --ink2:#5b605c; --line:#d9cdb6;
  --forest:#1e4d45; --terra:#c8553d; --mustard:#e0a83a; }
.block-container { max-width: 1120px; padding-top: 2rem; }
.ms { font-family: 'Material Symbols Rounded'; font-weight: normal; font-style: normal; font-size: 1.15em;
  line-height: 1; vertical-align: -0.2em; display: inline-block; font-variation-settings: 'FILL' 0, 'wght' 400; }
.ms.fill { font-variation-settings: 'FILL' 1, 'wght' 500; }
.serif { font-family: 'Fraunces', Georgia, serif; }
.lede { font-size: 1.08rem; line-height: 1.65; color: var(--ink2); max-width: 46rem; margin: .1rem 0 1.4rem; }
.muted { color: var(--ink2); font-size: .9rem; }
.kicker { text-transform: uppercase; letter-spacing: .14em; font-size: .74rem; font-weight: 600; color: var(--forest); }

/* titre de page avec soulignement dessiné */
.ptitle { font-family: 'Fraunces', Georgia, serif; font-weight: 700; font-size: 2.35rem; line-height: 1.1;
  color: var(--ink); margin: .2rem 0 .5rem; }
.ptitle .u { background: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 200 12'%3E%3Cpath d='M2 8 C 40 2, 80 11, 120 6 S 180 4, 198 7' stroke='%231e4d45' stroke-opacity='.45' stroke-width='3.5' fill='none' stroke-linecap='round'/%3E%3C/svg%3E") bottom left / 100% .45em no-repeat; padding-bottom: .12em; }

/* hero de l'accueil */
.hero { display: grid; grid-template-columns: 1.05fr 1fr; gap: 2.2rem; align-items: end; margin: .4rem 0 1.6rem; }
.hero h1 { font-family: 'Fraunces', Georgia, serif; font-size: 3.1rem; line-height: 1.02; margin: .4rem 0 .9rem;
  color: var(--ink); font-weight: 700; padding: 0; }
.hero h1 em { color: var(--forest); font-style: italic; font-weight: 500; }
.shelf { position: relative; display: flex; align-items: flex-end; justify-content: center; gap: 6px; padding: 0 10px; height: 190px; }
.shelf img, .shelf .fallback { height: 150px; width: auto; aspect-ratio: 2/3; object-fit: cover; border-radius: 2px 4px 4px 2px;
  box-shadow: 3px 4px 10px rgba(31,42,46,.25); transform-origin: bottom center; }
.shelf > :nth-child(3n+1) { transform: rotate(-1.5deg); }
.shelf > :nth-child(4n+2) { height: 164px; }
.shelf > :nth-child(5) { transform: rotate(4deg); }
.shelf::after { content: ""; position: absolute; left: 0; right: 0; bottom: -12px; height: 12px; border-radius: 2px;
  background: linear-gradient(#8c6a4f, #6e523b); box-shadow: 0 6px 10px rgba(31,42,46,.18); }

/* accueil : en-tête pleine largeur */
.masthead { display: flex; justify-content: space-between; align-items: baseline; border-bottom: 1.5px solid var(--ink);
  padding-bottom: .5rem; margin-bottom: 1.6rem; font-size: .78rem; letter-spacing: .14em; text-transform: uppercase;
  color: var(--ink2); }
.masthead b { color: var(--ink); letter-spacing: .14em; }
.big { font-family: 'Fraunces', Georgia, serif; font-weight: 700; font-size: 4.1rem; line-height: .98; letter-spacing: -.02em;
  color: var(--ink); margin: 0 0 1rem; }
.big em { font-style: italic; font-weight: 500; color: var(--forest); }
.intro { display: grid; grid-template-columns: 1.3fr 1fr; gap: 3rem; align-items: end; }
.intro .lede { margin: 0 0 .4rem; }

/* étagère pleine largeur */
.shelf.wide { justify-content: flex-start; gap: 7px; height: 235px; margin: 2.2rem 0 2.8rem; padding: 0 14px;
  overflow: visible; }
.shelf.wide img { height: 178px; }
.shelf.wide > :nth-child(3n+2) { height: 200px; }
.shelf.wide > :nth-child(4n) { height: 188px; }
.shelf.wide > :nth-child(5) { transform: none; }
.shelf.wide > :last-child { transform: rotate(9deg) translateX(10px); }
.shelf.wide::after { bottom: -14px; height: 14px; }

/* fiche de prêt */
.loan { position: relative; background-color: #fffdf8; border: 1px solid var(--line); border-radius: 3px;
  padding: 1.1rem 1.3rem 1.2rem 2.4rem; font-family: 'Courier Prime', 'Courier New', monospace; color: #33372f;
  background-image: repeating-linear-gradient(transparent 0 29px, #e9e1d0 29px 30px);
  background-position: 0 2.55rem; box-shadow: 0 1px 0 #e9e1d0, 3px 5px 14px rgba(31,42,46,.08);
  transform: rotate(-.6deg); }
.loan::before { content: ""; position: absolute; top: 0; bottom: 0; left: 1.5rem; border-left: 1px solid #d9b9a8; }
.loan .hd { display: flex; justify-content: space-between; font-size: .72rem; letter-spacing: .16em; text-transform: uppercase;
  border-bottom: 1.5px solid #33372f; padding-bottom: .35rem; margin-bottom: .5rem; }
.loan .row { display: grid; grid-template-columns: 7.2rem 1fr; line-height: 30px; font-size: .92rem; }
.loan .row span:first-child { color: #7b7f76; font-size: .78rem; text-transform: uppercase; letter-spacing: .08em; }
.loan .row b { font-weight: 700; }
.loan .stamp { position: absolute; right: 1.1rem; bottom: 1rem; width: 96px; height: 96px; border-radius: 50%;
  border: 2.5px solid var(--forest); color: var(--forest); display: grid; place-items: center; text-align: center;
  transform: rotate(-14deg); opacity: .78; font-size: .62rem; letter-spacing: .14em; text-transform: uppercase; line-height: 1.3;
  box-shadow: inset 0 0 0 4px #fffdf8, inset 0 0 0 5.5px var(--forest); }
.loan .stamp b { display: block; font-size: 1.25rem; letter-spacing: 0; font-family: 'Fraunces', Georgia, serif; }

/* bloc de recherche rapide */
.qs-title { font-family: 'Fraunces', Georgia, serif; font-size: 1.55rem; font-weight: 700; color: var(--ink); margin: 0 0 .2rem; }

/* les trois temps de la méthode */
.steps3 { display: grid; grid-template-columns: repeat(3, 1fr); border-top: 1.5px solid var(--ink); margin: 3rem 0 2.4rem; }
.steps3 > div { padding: 1rem 1.4rem 0 0; }
.steps3 > div + div { padding-left: 1.4rem; border-left: 1px solid var(--line); }
.steps3 .r { font-family: 'Fraunces', Georgia, serif; font-style: italic; color: var(--forest); font-size: 1.05rem; }
.steps3 h4 { font-family: 'Fraunces', Georgia, serif; font-size: 1.2rem; margin: .3rem 0 .35rem; padding: 0; color: var(--ink); }
.steps3 p { color: var(--ink2); font-size: .92rem; line-height: 1.55; margin: 0; }

/* cartes d'entrée */
.door { border-top: 1.5px solid var(--ink); padding: .9rem 0 .2rem; margin-bottom: .9rem; }
.door .top { display: flex; justify-content: space-between; align-items: baseline; }
.door .no { font-family: 'Fraunces', Georgia, serif; font-style: italic; font-size: 1rem; color: var(--forest); }
.door .top .ms { color: var(--ink2); font-size: 1.35rem; }
.door h3 { font-family: 'Fraunces', Georgia, serif; margin: .5rem 0 .4rem; font-size: 1.55rem; color: var(--ink); padding: 0; }
.door p { color: var(--ink2); margin: 0; line-height: 1.6; max-width: 30rem; }
.door .meta { font-size: .8rem; color: var(--ink2); margin-top: .7rem; display: flex; gap: 1.1rem; }

.stats { display: flex; gap: 2.4rem; flex-wrap: wrap; margin: .5rem 0 1rem; }
.stat b { font-family: 'Fraunces', Georgia, serif; font-size: 1.9rem; color: var(--ink); display: block; line-height: 1.1; }
.stat span { color: var(--ink2); font-size: .85rem; }

.chip { display: inline-flex; align-items: center; gap: .3rem; padding: .14rem .62rem; border-radius: 999px;
  font-size: .78rem; font-weight: 500; color: var(--ink); background: transparent; border: 1px solid var(--line);
  margin: 0 .3rem .35rem 0; white-space: nowrap; }
.chip.soft { color: var(--ink2); }
.genre { text-transform: uppercase; letter-spacing: .12em; font-size: .7rem; font-weight: 600; color: var(--forest); }

/* couvertures */
.cover { position: relative; width: 132px; flex: none; }
.cover img, .cover .fallback { width: 132px; aspect-ratio: 2/3; object-fit: cover; border-radius: 3px 6px 6px 3px;
  box-shadow: 4px 6px 14px rgba(31,42,46,.28); display: block; background: #e8dfcd; }
.fallback { background: var(--c) !important; color: #fff; display: flex !important; flex-direction: column;
  justify-content: space-between; padding: .7rem .6rem; font-family: 'Fraunces', Georgia, serif; font-size: .86rem;
  line-height: 1.2; box-sizing: border-box; border-left: 6px solid rgba(0,0,0,.18); }
.fallback small { font-family: 'Work Sans', sans-serif; font-size: .66rem; opacity: .85; }
.ribbon { position: absolute; top: -6px; left: 12px; width: 34px; height: 46px; background: var(--forest); color: #fff;
  font-family: 'Fraunces', Georgia, serif; font-weight: 700; font-size: 1.15rem; display: flex; justify-content: center;
  padding-top: 7px; box-sizing: border-box; clip-path: polygon(0 0, 100% 0, 100% 100%, 50% 78%, 0 100%);
  box-shadow: 0 2px 4px rgba(0,0,0,.2); }

/* fiche de recommandation */
.fiche { display: flex; gap: 1.5rem; background: var(--card); border: 1px solid var(--line); border-radius: 14px;
  padding: 1.4rem 1.5rem; margin: 0 0 .4rem; }
.fiche-body { flex: 1; min-width: 0; }
.fiche-head { display: flex; justify-content: space-between; gap: 1rem; align-items: flex-start; }
.fiche h3 { font-family: 'Fraunces', Georgia, serif; font-size: 1.5rem; line-height: 1.15; margin: .35rem 0 .15rem;
  color: var(--ink); padding: 0; }
.fiche .author { color: var(--ink2); font-style: italic; }
.fiche .meta { color: var(--ink2); font-size: .84rem; margin-top: .4rem; display: flex; gap: 1rem; flex-wrap: wrap; }
.fiche .meta .star { color: var(--ink2); }
.ring { --p: 50; width: 78px; height: 78px; flex: none; border-radius: 50%; display: grid; place-items: center;
  background: conic-gradient(var(--c) calc(var(--p) * 1%), #ebe2d0 0); }
.ring > div { width: 62px; height: 62px; border-radius: 50%; background: var(--card); display: grid; place-items: center;
  text-align: center; line-height: 1; }
.ring b { font-family: 'Fraunces', Georgia, serif; font-size: 1.3rem; color: var(--ink); }
.ring small { display: block; font-size: .58rem; color: var(--ink2); letter-spacing: .06em; text-transform: uppercase; margin-top: 2px; }
.crit { display: grid; grid-template-columns: repeat(auto-fill, minmax(190px, 1fr)); gap: .45rem 1.3rem; margin: 1rem 0 .8rem; }
.crit .row { font-size: .8rem; color: var(--ink2); }
.crit .row .lab { display: flex; justify-content: space-between; margin-bottom: 3px; }
.crit .bar { height: 6px; background: #ebe2d0; border-radius: 3px; overflow: hidden; }
.crit .bar span { display: block; height: 100%; background: var(--c); border-radius: 3px; }
.why { list-style: none; padding: 0; margin: .2rem 0 .4rem; }
.why li { font-size: .93rem; line-height: 1.5; color: var(--ink); margin: 0 0 .3rem; padding-left: 1.6rem; position: relative; }
.why li .ms { position: absolute; left: 0; top: .2rem; color: var(--forest); }
.quote { margin: .8rem 0 0; padding: .7rem 1rem; background: #f3ecdf; border-radius: 8px; font-family: 'Fraunces', Georgia, serif;
  font-style: italic; color: #3c3a33; font-size: .97rem; line-height: 1.5; }
.quote small { display: block; font-family: 'Work Sans', sans-serif; font-style: normal; font-size: .74rem; color: var(--ink2); margin-top: .35rem; }
.warn { font-size: .83rem; color: var(--ink2); margin-top: .45rem; }

/* fiches compactes (conversation) */
.minis { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: .9rem; margin: .6rem 0 .2rem; }
.mini { background: var(--card); border: 1px solid var(--line); border-radius: 12px; padding: .8rem; display: flex; gap: .75rem;
  min-width: 0; }
.mini > div:last-child { min-width: 0; overflow-wrap: anywhere; }
.mini .cover, .mini .cover img, .mini .cover .fallback { width: 62px; }
.mini .cover .fallback { font-size: .55rem; padding: .3rem; }
.mini .ribbon { width: 22px; height: 30px; font-size: .8rem; padding-top: 4px; left: 6px; top: -4px; }
.mini .t { font-family: 'Fraunces', Georgia, serif; font-weight: 700; font-size: .98rem; line-height: 1.2; color: var(--ink);; display: -webkit-box; -webkit-line-clamp: 3; -webkit-box-orient: vertical; overflow: hidden; }
.mini .chip { white-space: normal; font-size: .7rem; }
.mini .a { font-size: .8rem; color: var(--ink2); font-style: italic; margin: .15rem 0 .35rem; }
.mini .s { font-size: .8rem; font-weight: 600; color: var(--c); }
.engine-note { font-size: .8rem; color: var(--ink2); margin-top: .5rem; display: flex; gap: .4rem; align-items: center; }

/* galerie des livres suivants (rangs 4 à 12) */
.gallery { display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 1.6rem 1.4rem; margin: .8rem 0 1rem; }
.gcard { position: relative; min-width: 0; }
.gcard .cover, .gcard .cover img, .gcard .cover .fallback { width: 100%; }
.gcard .cover img, .gcard .cover .fallback { transition: transform .18s ease, box-shadow .18s ease; }
.gcard:hover .cover img, .gcard:hover .cover .fallback { transform: translateY(-4px) rotate(-1deg);
  box-shadow: 6px 10px 18px rgba(31,42,46,.3); }
.gcard .cover .fallback { font-size: .72rem; }
.gnum { position: absolute; top: 6px; left: 6px; min-width: 24px; height: 24px; padding: 0 5px; border-radius: 12px;
  background: rgba(31,42,46,.82); color: #fff; font-family: 'Fraunces', Georgia, serif; font-weight: 700; font-size: .8rem;
  display: grid; place-items: center; box-sizing: border-box; }
.gt { font-family: 'Fraunces', Georgia, serif; font-weight: 700; font-size: .95rem; line-height: 1.2; margin-top: .55rem;
  color: var(--ink); display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical; overflow: hidden; }
.ga { font-size: .74rem; color: var(--ink2); font-style: italic; margin: .1rem 0 .35rem; white-space: nowrap;
  overflow: hidden; text-overflow: ellipsis; }
.gs { height: 4px; background: #ebe2d0; border-radius: 2px; overflow: hidden; }
.gs span { display: block; height: 100%; background: var(--c); }
.gp { font-size: .7rem; color: var(--ink2); margin-top: .2rem; }

.empty { text-align: center; padding: 2.5rem 1rem; background: var(--card); border: 1px dashed var(--line); border-radius: 14px; }
.empty .ms { font-size: 3rem; color: var(--forest); }
.empty h3 { font-family: 'Fraunces', Georgia, serif; margin: .4rem 0; padding: 0; }

.step { display: flex; align-items: center; gap: .65rem; margin: 1.3rem 0 .3rem; }
.step .n { width: 30px; height: 30px; border-radius: 50%; background: var(--forest); color: var(--paper);
  display: grid; place-items: center; font-family: 'Fraunces', Georgia, serif; font-weight: 700; }
.step b { font-family: 'Fraunces', Georgia, serif; font-size: 1.22rem; color: var(--ink); }
.step span.h { color: var(--ink2); font-size: .85rem; }

@media (max-width: 760px) {
  .big { font-size: 2.6rem; } .intro, .steps3 { grid-template-columns: 1fr; }
  .steps3 > div + div { padding-left: 0; border-left: 0; border-top: 1px solid var(--line); }
  .shelf.wide img { height: 120px; } .shelf.wide { height: 160px; overflow: hidden; }
  .hero { grid-template-columns: 1fr; } .hero h1 { font-size: 2.3rem; }
  .fiche { flex-direction: column; } .minis { grid-template-columns: 1fr; }
  .shelf img, .shelf .fallback { height: 120px; } .shelf { height: 150px; }
  .gallery { grid-template-columns: repeat(3, minmax(0, 1fr)); }
  .doors { grid-template-columns: 1fr; }
}
</style>
"""


def apply_style():
    st.markdown(CSS, unsafe_allow_html=True)


def _esc(x) -> str:
    return html.escape(str(x))


def icon(name: str, fill: bool = False) -> str:
    return f'<span class="ms{" fill" if fill else ""}">{name}</span>'


def page_title(text: str, underline: str | None = None, kicker: str | None = None):
    """Titre de page ; le mot `underline` reçoit un soulignement dessiné à la main."""
    t = _esc(text)
    if underline:
        t = t.replace(_esc(underline), f'<span class="u">{_esc(underline)}</span>', 1)
    k = f'<div class="kicker">{_esc(kicker)}</div>' if kicker else ""
    st.markdown(f'{k}<div class="ptitle">{t}</div>', unsafe_allow_html=True)


def lede(text: str):
    st.markdown(f'<p class="lede">{text}</p>', unsafe_allow_html=True)


def step(n: int, title: str, hint: str = ""):
    h = f'<span class="h">{_esc(hint)}</span>' if hint else ""
    st.markdown(f'<div class="step"><div class="n">{n}</div><b>{_esc(title)}</b>{h}</div>', unsafe_allow_html=True)


def genre_color(g: str) -> str:
    return ACCENT


def chip(text: str, color: str = ACCENT, soft: bool = False) -> str:
    return f'<span class="chip{" soft" if soft else ""}">{_esc(text)}</span>'


def cover_html(b, rank: int | None = None) -> str:
    """Couverture Goodreads, ou couverture de secours aux couleurs du genre."""
    c = genre_color(b["genre_main"])
    url = b.get("coverImg") if hasattr(b, "get") else None
    fallback = (f'<div class="fallback" style="--c:{c}"><span>{_esc(b["title"][:60])}</span>'
                f'<small>{_esc(b["author"])}</small></div>')
    img = (f'<img src="{_esc(url)}" alt="" loading="lazy" referrerpolicy="no-referrer">'
           if isinstance(url, str) and url.startswith("http") else fallback)
    rib = f'<div class="ribbon">{rank}</div>' if rank else ""
    return f'<div class="cover">{img}{rib}</div>'


def shelf_html(books, wide: bool = False) -> str:
    parts = []
    for _, b in books.iterrows():
        url = b.get("coverImg")
        if isinstance(url, str) and url.startswith("http"):
            parts.append(f'<img src="{_esc(url)}" alt="{_esc(b["title"])}" title="{_esc(b["title"])}" '
                         'loading="lazy" referrerpolicy="no-referrer">')
    return f'<div class="shelf{" wide" if wide else ""}">' + "".join(parts) + "</div>"


def available_backends():
    return [b for b in ["sbert", "fasttext", "word2vec", "tfidf"]
            if (config.ARTIFACTS / b / "labels.npz").exists()]


@st.cache_resource(show_spinner="Chargement du moteur (une trentaine de secondes la première fois)…")
def _load_recommender(backend: str, catalogue_mtime: float) -> Recommender:
    rec = Recommender(backend)
    if "coverImg" not in rec.books.columns:        # catalogue préparé avant l'ajout des couvertures
        rec.books["coverImg"] = None
    # préchauffage : le 1er encodage (PyTorch) et la 1re projection UMAP (compilation numba) coûtent
    # ~20 s ; on les paie ici, une seule fois, plutôt qu'au premier clic de l'utilisateur
    warm = UserProfile(description="A dark family story about secrets, guilt and identity.",
                       genres=["psychologique"], themes=["identite"])
    rec.recommend(warm)
    rec.user_point(warm)
    return rec


def get_recommender(backend: str) -> Recommender:
    """Le cache est invalidé dès que books.parquet change (nouvelle préparation, ajout de colonnes)."""
    mtime = config.BOOKS_PARQUET.stat().st_mtime if config.BOOKS_PARQUET.exists() else 0.0
    return _load_recommender(backend, mtime)


def record_response(prof: UserProfile, result: dict, rec: Recommender, source: str, guided: dict | None = None):
    """Enregistre la réponse dans data/responses/ (JSONL + CSV). Un échec d'écriture ne bloque pas l'app."""
    from src.storage import save_response
    try:
        save_response(prof, result, rec, source, guided)
    except OSError as e:
        st.toast(f"Réponse non enregistrée : {e}", icon=":material/warning:")


def user_point(rec: Recommender, p: UserProfile):
    """Position du profil sur la carte UMAP, mémorisée pour la session (évite de la recalculer à chaque clic)."""
    key = (rec.backend_name, repr(p.to_dict()))
    cache = st.session_state.setdefault("_user_point", {})
    if key not in cache:
        cache.clear()
        cache[key] = rec.user_point(p)
    return cache[key]


def runners_up(r: dict, rec: Recommender, n: int = 9) -> list[int]:
    """Livres classés juste après le top 3, avec la même règle de diversité (un livre par auteur)."""
    top = set(r["top"])
    seen = {rec.books.at[i, "author"] for i in top}
    out = []
    for i in r["ranking"]:
        i = int(i)
        a = rec.books.at[i, "author"]
        if i in top or a in seen:
            continue
        out.append(i)
        seen.add(a)
        if len(out) == n:
            break
    return out


def gallery_html(idx: list[int], r: dict, rec: Recommender, start: int = 4) -> str:
    cards = []
    for n, i in enumerate(idx, start):
        b = rec.books.iloc[i]
        c = genre_color(b["genre_main"])
        tip = _esc(str(b["description"])[:220] + "…")
        cards.append(f'<div class="gcard" style="--c:{c}" title="{tip}">{cover_html(b)}'
                     f'<div class="gnum">{n}</div><div class="gt">{_esc(b["title"])}</div>'
                     f'<div class="ga">{_esc(b["author"])}</div>'
                     f'<div class="gs"><span style="width:{_pct(r["total"][i])}%"></span></div>'
                     f'<div class="gp">{_pct(r["total"][i])} / 100</div></div>')
    return '<div class="gallery">' + "".join(cards) + "</div>"


def sidebar() -> Recommender | None:
    apply_style()
    av = available_backends()
    if not av:
        st.sidebar.error("Aucun index trouvé. Lancez `python -m src.data_prep` puis "
                         "`python -m src.indexing --backend all`.")
        return None
    cur = st.session_state.get("backend", av[0])
    b = st.sidebar.selectbox("Modèle d'embeddings", av, index=av.index(cur) if cur in av else 0,
                             format_func=lambda x: BACKEND_FR[x])
    if b != st.session_state.get("backend"):
        st.session_state["backend"] = b
        if "profile" in st.session_state:          # on recalcule avec le nouveau modèle
            st.session_state["result"] = get_recommender(b).recommend(st.session_state["profile"])
    rec = get_recommender(b)
    n = f"{len(rec.books):,}".replace(",", " ")
    st.sidebar.caption(f"{n} romans, synopsis en anglais. Vous pouvez écrire en français.")
    return rec


def _pct(x: float) -> int:
    return max(0, min(100, round(x * 100)))


def _meta(b) -> str:
    items = []
    if b["pages"] == b["pages"] and b["pages"]:
        items.append(f'{icon("menu_book")} {int(b["pages"])} pages')
    if b["year"] == b["year"] and b["year"]:
        items.append(f'{icon("calendar_month")} {int(b["year"])}')
    if b["rating"] == b["rating"]:
        items.append(f'<span class="star">{icon("star", True)}</span> {str(b["rating"]).replace(".", ",")} sur Goodreads')
    return "".join(f"<span>{x}</span>" for x in items)


def book_card(n: int, e: dict, rec: Recommender) -> str:
    """Fiche complète d'un livre recommandé, construite à partir de l'explication du moteur."""
    b = rec.books.iloc[e["book_idx"]]
    c = genre_color(b["genre_main"])
    pct = _pct(e["score"])
    genres = [f'<span class="genre">{_esc(labels.fr(labels.GENRES, b["genre_main"]))}</span>']
    crit = sorted(e["criteria"].items(), key=lambda kv: -e["contrib"].get(kv[0], 0))[:4]
    bars = "".join(
        f'<div class="row"><div class="lab"><span>{icon(CRIT_ICONS.get(k, "tune"))} {_esc(k)}</span>'
        f'<span>{_pct(v)}</span></div><div class="bar"><span style="width:{_pct(v)}%"></span></div></div>'
        for k, v in crit)
    why = "".join(f'<li>{icon("check_circle")}{_esc(l)}</li>' for l in e["lines"])
    quote = ""
    if e.get("sentence"):
        cos = f"{e['sentence_sim']:.2f}".replace(".", ",")
        quote = (f'<div class="quote">« {_esc(e["sentence"])} »<small>{icon("format_quote")} passage du synopsis '
                 f'le plus proche de ce que vous avez écrit (cosinus {cos})</small></div>')
    warns = "".join(f'<div class="warn">{icon("error")} {_esc(x)}</div>' for x in e.get("notes", []))
    if e.get("weak"):
        warns += f'<div class="warn">{icon("info")} Correspondance faible : une description plus détaillée aiderait.</div>'
    return (f'<div class="fiche" style="--c:{c}">{cover_html(b, n)}<div class="fiche-body">'
            f'<div class="fiche-head"><div>{"".join(genres)}<h3>{_esc(e["title"])}</h3>'
            f'<div class="author">{_esc(e["author"])}</div><div class="meta">{_meta(b)}</div></div>'
            f'<div class="ring" style="--p:{pct}"><div><div><b>{pct}</b><small>sur 100</small></div></div></div></div>'
            f'<p class="muted" style="margin:1rem 0 0;font-size:.78rem">Couverture par bloc de critères (similarité sémantique normalisée, de 0 à 100)</p><div class="crit" style="margin-top:.4rem">{bars}</div><ul class="why">{why}</ul>{quote}{warns}</div></div>')


def mini_cards(expls: list[dict], rec: Recommender) -> str:
    out = []
    for n, e in enumerate(expls, 1):
        b = rec.books.iloc[e["book_idx"]]
        c = genre_color(b["genre_main"])
        out.append(f'<div class="mini" style="--c:{c}">{cover_html(b, n)}<div><div class="t">{_esc(e["title"])}</div>'
                   f'<div class="a">{_esc(e["author"])}</div><div class="genre">{_esc(labels.fr(labels.GENRES, b["genre_main"]))}</div>'
                   f'<div class="s">couverture {_pct(e["score"])} / 100</div></div></div>')
    return '<div class="minis">' + "".join(out) + "</div>"


def show_cards(expls: list[dict], rec: Recommender):
    for n, e in enumerate(expls, 1):
        st.markdown(book_card(n, e, rec), unsafe_allow_html=True)
        with st.expander("Lire le synopsis", icon=":material/auto_stories:"):
            st.write(rec.books.iloc[e["book_idx"]]["description"])


def profile_chips(p: UserProfile) -> str:
    out = [chip(labels.fr(labels.GENRES, g)) for g in p.genres]
    out += [chip(labels.fr(labels.THEMES, t)) for t in p.themes]
    out += [chip(labels.fr(labels.ATMOSPHERES, a)) for a in p.atmospheres]
    out += [chip(labels.fr(labels.STYLES, s)) for s in p.styles]
    if p.avoid_text():
        out.append(chip("sans " + p.avoid_text()[:40], soft=True))
    return "".join(out)


def profile_summary(p: UserProfile, rec: Recommender) -> list[tuple[str, str]]:
    rows = [("Description", p.description or "-")]
    if p.liked_book is not None:
        rows.append(("Livre aimé", rec.books.loc[rec.books["book_id"] == p.liked_book, "title"].iloc[0]))
    rows += [
        ("Genres", ", ".join(labels.fr(labels.GENRES, g) for g in p.genres) or "-"),
        ("Thèmes", ", ".join([labels.fr(labels.THEMES, t) for t in p.themes] + ([p.themes_other] if p.themes_other else [])) or "-"),
        ("Atmosphère", ", ".join(labels.fr(labels.ATMOSPHERES, a) for a in p.atmospheres) or "-"),
        ("Style", ", ".join(labels.fr(labels.STYLES, s) for s in p.styles) or "-"),
        ("Période", labels.PERIODS[p.period]),
        ("Longueur", labels.LENGTHS[p.length][0]),
        ("Complexité / rythme", f"{p.complexity}/5, {p.pace}/5"),
        ("Importance thèmes / style / atmosphère", f"{p.imp_themes}, {p.imp_style}, {p.imp_atmosphere} (sur 5)"),
        ("À éviter", p.avoid_text() or "-"),
        ("Âge", f"{p.age} ans"),
    ]
    return rows

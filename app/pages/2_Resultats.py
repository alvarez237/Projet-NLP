import pandas as pd
import streamlit as st

from common import (BACKEND_FR, gallery_html, icon, page_title, profile_chips, profile_summary,  # noqa: E402
                    runners_up, show_cards, sidebar, user_point)
from src import viz  # noqa: E402

rec = sidebar()
if rec is None:
    st.stop()

if "result" not in st.session_state:
    page_title("Vos résultats", underline="résultats", kicker="Résultats")
    st.markdown(f"""<div class="empty">{icon("bookmark_add", True)}<h3>Pas encore de recommandations</h3>
    <p class="muted">Remplissez le questionnaire ou discutez avec l'assistant : vos trois livres
    apparaîtront ici.</p></div>""", unsafe_allow_html=True)
    c1, c2, _ = st.columns([1, 1, 2])
    c1.page_link("pages/1_Questionnaire.py", label="Questionnaire", icon=":material/edit_note:")
    c2.page_link("pages/4_Chatbot.py", label="Chatbot", icon=":material/forum:")
    st.stop()

r, p = st.session_state["result"], st.session_state["profile"]
# résultat calculé avec un autre catalogue ou sans explications : on le recalcule une fois et on le garde
if r.get("explanations") is None or len(r["total"]) != len(rec.books):
    r = rec.recommend(p)
    st.session_state["result"] = r
expls = r["explanations"]

page_title("Trois livres pour vous", underline="pour vous", kicker="Résultats")
n = f"{len(rec.books):,}".replace(",", " ")
st.markdown(f'<p class="muted">Classés parmi {n} romans par le modèle {BACKEND_FR[rec.backend_name]}. '
            "Le <b>score de couverture</b> (sur 100) agrège la correspondance sémantique de chaque bloc de critères "
            "(description, thèmes, atmosphère, style, genre…) : moyenne pondérée Σ w·s / Σ w, puis pénalités.</p>"
            f'<div style="margin:.2rem 0 1.2rem">{profile_chips(p)}</div>', unsafe_allow_html=True)
for w in r["warnings"]:
    st.warning(w, icon=":material/info:")

show_cards(expls, rec)

c1, c2, _ = st.columns([1, 1, 2])
c1.page_link("pages/1_Questionnaire.py", label="Modifier mes réponses", icon=":material/edit:")
c2.page_link("pages/4_Chatbot.py", label="Affiner avec le chatbot", icon=":material/forum:")

# ---------------------------------------------------------------- galerie des suivants
nxt = runners_up(r, rec, 10)
if nxt:
    st.markdown("## Juste derrière")
    st.markdown('<p class="muted">Les dix livres suivants du classement, toujours un seul par auteur. '
                "Survolez une couverture pour lire le début du synopsis.</p>", unsafe_allow_html=True)
    st.markdown(gallery_html(nxt, r, rec), unsafe_allow_html=True)

# ---------------------------------------------------------------- détail du calcul
st.markdown("## Comment ce classement a été calculé")
VIEWS = {"crit": ":material/radar: Par critère", "genre": ":material/local_library: Par genre",
         "map": ":material/scatter_plot: Carte", "dist": ":material/bar_chart: Distribution",
         "table": ":material/table_rows: Tableau", "profil": ":material/person: Votre profil"}
# un seul graphique calculé et envoyé au navigateur à la fois (la carte seule pèse ~1 Mo)
view = st.segmented_control("Vue", list(VIEWS), format_func=VIEWS.get, default="crit",
                            key="res_view", label_visibility="collapsed") or "crit"

if view == "crit":
    c1, c2 = st.columns(2)
    c1.plotly_chart(viz.radar(expls), width="stretch")
    c2.plotly_chart(viz.contributions(expls), width="stretch")
    hm = viz.theme_heatmap(rec, r, expls)
    if hm is not None:
        st.plotly_chart(hm, width="stretch")
elif view == "genre":
    st.plotly_chart(viz.genre_bars(r["by_genre"], p.genres), width="stretch")
elif view == "map":
    # étoile = centre des 15 synopsis les plus proches du texte ; sans description, projection UMAP du profil
    uxy = viz.user_position(rec, r)
    star_how = "au centre des 15 synopsis les plus proches de votre texte"
    if uxy is None:
        uxy, star_how = user_point(rec, p), "par projection de vos thèmes et ambiances"
    c_map, c_txt = st.columns([2.6, 1], gap="medium")
    with c_map:
        st.plotly_chart(viz.similarity_map(rec, r, uxy, "score"), width="stretch")
    f = viz.map_facts(rec, r, uxy)
    nb = f"{f['n']:,}".replace(",", " ")
    with c_txt:
        st.markdown("#### Comment lire la carte")
        st.markdown(f"""
- **Chaque point est un livre** ({nb} au total). Sa place vient de l'embedding de son synopsis : le modèle
  transforme le texte en un vecteur de 384 nombres, puis UMAP l'écrase sur 2 dimensions en gardant les voisins
  proches.
- **Deux points proches = deux histoires proches.** Les livres se regroupent donc par sujet, sans qu'on leur ait
  donné de genre : les noms des régions sont calculés après coup (genre dominant et thème le plus fréquent).
- **L'étoile, c'est vous**, placée {star_how}.
- **Les points verts** sont les 2 000 livres les mieux notés pour vous (plus foncé = meilleur score). S'ils se
  concentrent autour de l'étoile, c'est surtout votre texte qui a décidé ; s'ils sont dispersés, ce sont plutôt
  vos thèmes, ambiances et genres.
- **Les numéros** sont vos trois livres, reliés à l'étoile par un trait.
""")
        if "region" in f:
            neigh = ", ".join(f"{g.lower()} {v:.0%}".replace(".", ",") for g, v in f["neighbours"])
            st.markdown(f"#### Ce que la carte dit de vous\n"
                        f"Votre étoile tombe dans la région **{f['region']}**. Parmi les 200 livres les plus proches "
                        f"d'elle sur la carte : {neigh}.")
        rows = []
        for d in f["books"]:
            line = f"**{d['n']}. {d['title'][:45]}**"
            if "rank" in d:
                rk = "1er" if d["rank"] == 1 else f"{d['rank']:,}e".replace(",", " ")
                line += f" : {rk} synopsis le plus proche de votre texte"
            if "map_dist" in d and "typical_dist" in f:
                near = d["map_dist"] < 0.5 * f["typical_dist"]
                line += " ; " + ("près de l'étoile sur la carte" if near else "loin de l'étoile sur la carte")
            rows.append(line)
        st.markdown("\n".join(f"- {x}" for x in rows))
        st.caption("Attention : la carte ne montre que la proximité des synopsis, déformée par le passage à 2 "
                   "dimensions. Un livre loin de l'étoile peut être bien classé grâce aux thèmes, à l'ambiance ou "
                   "au genre : c'est le score complet qui décide, pas la distance sur la carte.")
elif view == "dist":
    top30 = r["ranking"][:30]
    st.plotly_chart(viz.score_distribution(r, rec.books["title"].iloc[top30].tolist()), width="stretch")
    st.caption("En haut, le score de chaque livre du catalogue : plus la barre est foncée, plus le score est élevé. "
               "En bas, un zoom sur les 30 premiers du classement ; les numéros 1, 2, 3 sont vos recommandations "
               "(un seul livre par auteur, d'où d'éventuels trous). Survolez une barre pour voir le titre.")
elif view == "table":
    idx = list(r["top"]) + nxt
    tab = pd.DataFrame({"Rang": range(1, len(idx) + 1),
                        "Couverture": rec.books["coverImg"].iloc[idx].values,
                        "Titre": rec.books["title"].iloc[idx].values, "Auteur": rec.books["author"].iloc[idx].values,
                        "Score": r["total"][idx].round(3),
                        **{k: v[idx].round(2) for k, v in r["scores"].items()}})
    st.dataframe(tab, hide_index=True, width="stretch", row_height=70,
                 column_config={"Couverture": st.column_config.ImageColumn(" ", width="small"),
                                "Rang": st.column_config.NumberColumn("#", width="small"),
                                "Score": st.column_config.ProgressColumn("Score", min_value=0, max_value=1,
                                                                         format="%.2f")})
else:
    st.table(pd.DataFrame(profile_summary(p, rec), columns=["Critère", "Votre réponse"]).set_index("Critère"))

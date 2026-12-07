import numpy as np
import pandas as pd
import streamlit as st

from common import BACKEND_FR, labels, sidebar  # noqa: E402
from src.backends import cosine  # noqa: E402
from src.engine import CRITERIA_FR  # noqa: E402
from src.preprocessing import clean_text, detect_language, normalize  # noqa: E402

rec = sidebar()
if rec is None:
    st.stop()

from common import page_title  # noqa: E402
page_title("Sous le capot", underline="capot", kicker="Méthode")
st.markdown('<p class="lede">Du texte que vous écrivez jusqu\'au score de chaque livre, étape par étape.</p>',
            unsafe_allow_html=True)
st.graphviz_chart("""
digraph { bgcolor="transparent"; edge [color="#8a7f6a"];
  rankdir=LR; node [shape=box, style="rounded", fontname="Georgia", color="#8a7f6a", fontcolor="#25221d", fontsize=11];
  q [label="Questionnaire\\ntexte libre + choix + Likert"];
  pre [label="Prétraitement\\nnettoyage, langue"];
  emb [label="Embeddings\\nTF-IDF / Word2Vec /\\nfastText / SBERT"];
  cat [label="Catalogue Goodreads\\nsynopsis + étagères"];
  zs [label="Zero-shot\\nthèmes, atmosphère,\\nstyle, genre"];
  cos [label="Similarité cosinus\\npar critère"];
  sc [label="Score pondéré\\n+ pénalités\\n+ filtres"];
  top [label="Top 3\\n+ explication"];
  q -> pre -> emb -> cos; cat -> emb; emb -> zs -> cos; cos -> sc -> top;
}""")

st.subheader("Formule du score de couverture")
st.markdown("Comme le *coverage score* du sujet, chaque bloc de critères $k$ (description, livre aimé, thèmes, "
            "atmosphère, style, genre, complexité, rythme) reçoit un score sémantique $s_k(b)$ entre 0 et 1 ; "
            "la couverture est leur moyenne pondérée, puis on retire les pénalités.")
st.latex(r"S_{sem}(b)=\frac{\sum_k w_k\, s_k(b)}{\sum_k w_k}")
st.latex(r"S(b)=S_{sem}(b)-w_6\,\frac{\max(0,\,s_{\text{éviter}}(b)-\tau)}{1-\tau}-\delta_{période}-\delta_{longueur}")
st.markdown("""
| Critère | Calcul de $s_k$ | Poids $w_k$ |
|---|---|---|
| Description libre | cosinus(texte, synopsis), min-max entre le 1er centile et le maximum | 3 |
| Livre aimé | 0,5 cosinus des synopsis + 0,25 cosinus des profils thèmes/atmosphère/style + 0,25 cosinus des profils de genre | 3 |
| Thèmes | moyenne des rangs centiles du livre pour chaque thème choisi | Likert importance (1-5) |
| Atmosphère | idem avec les atmosphères | Likert importance (1-5) |
| Style | idem avec les styles (+ étagères Goodreads) | Likert importance (1-5) |
| Genre | $\\max_u \\max_g A_{u,g}\\,G_{b,g}$, $A$ = affinité entre genres | 2 |
| Complexité, rythme | $1-\\lvert u-l\\rvert/4$, ignorés si laissés à 3 (sans préférence) | 1 et 1 |

Filtres durs : âge (public jeunesse / young adult / adulte) et exclusion du livre aimé.
Filtres souples : malus de 0,05 si la période ou la longueur ne correspondent pas.
Diversité : un seul livre par auteur dans le top 3.
""")
st.json({"poids": rec.weights, "seuils": rec.th}, expanded=False)

st.subheader("Zero-shot : comment un livre reçoit ses thèmes")
st.markdown("Chaque thème est décrit par une phrase anglaise. On calcule le cosinus entre l'embedding du synopsis "
            "et celui de cette phrase, puis le **rang centile** du livre parmi tout le catalogue : 0,90 signifie "
            "que le livre est plus proche du thème que 90 % des livres.")
ex = st.selectbox("Exemple de livre", rec.books.sort_values("numRatings", ascending=False)["title"].head(300))
i = int(np.where(rec.books["title"] == ex)[0][0])
k = rec.keys["themes"]
df = pd.DataFrame({"Thème": [labels.fr(labels.THEMES, t) for t in k], "Cosinus brut": rec.raw["themes"][i],
                   "Rang centile": rec.pct["themes"][i]}).sort_values("Rang centile", ascending=False)
st.dataframe(df.head(8).round(3), hide_index=True)

if "profile" in st.session_state:
    p, r = st.session_state["profile"], st.session_state["result"]
    st.subheader("Votre profil, étape par étape")
    st.markdown(f"**1. Texte analysé** ({len(p.description.split())} mots, langue détectée : "
                f"`{detect_language(p.description)}`)")
    st.code(clean_text(p.description) or "—", language=None)
    if not rec.be.multilingual:
        st.markdown("Texte normalisé pour le modèle " + BACKEND_FR[rec.backend_name] + " :")
        st.code(normalize(p.description), language=None)
    v = rec.encode(p.description) if p.description else None
    if v is not None:
        dim = v.shape[1]
        st.markdown(f"**2. Embedding** : vecteur de dimension {dim} (modèle {BACKEND_FR[rec.backend_name]}).")
        sims = cosine(v, rec.E)[0]
        best = np.argsort(-sims)[:5]
        st.markdown("**3. Synopsis les plus proches de votre texte seul** (cosinus brut) :")
        st.dataframe(pd.DataFrame({"Titre": rec.books["title"].iloc[best].values,
                                   "Cosinus": sims[best].round(3)}), hide_index=True)
    st.markdown("**4. Scores par critère pour le top 3** (après normalisation), poids et score final :")
    rows = []
    for e in r["explanations"]:
        i = e["book_idx"]
        row = {"Livre": e["title"]}
        row.update({f"{CRITERIA_FR[c]} (w={r['weights'][c]:g})": round(float(r['scores'][c][i]), 3) for c in r["weights"]})
        row.update({"S_sem": round(float(r["semantic"][i]), 3), "Pénalité": round(float(r["penalty"][i]), 3),
                    "Malus": round(float(r["malus_period"][i] + r["malus_length"][i]), 3),
                    "Score final": round(float(r["total"][i]), 3)})
        rows.append(row)
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
else:
    st.info("Remplissez le questionnaire pour voir le détail du calcul sur votre profil.")

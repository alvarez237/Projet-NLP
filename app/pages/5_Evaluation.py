import pandas as pd
import streamlit as st

from common import page_title, sidebar  # noqa: E402
from src import config, viz  # noqa: E402

sidebar()
page_title("Quel modèle recommande le mieux ?", underline="le mieux", kicker="Évaluation")
st.markdown("""
**Protocole.** 16 profils tests (fichier `eval/profiles.json`), chacun rédigé en français et en anglais.
Un livre est jugé pertinent s'il porte les étagères Goodreads attendues (par ex. *Dystopia* pour le profil
« dystopie ») : ces étiquettes viennent des votes des lecteurs, pas du synopsis.

- **texte seul** : seule la description libre est utilisée, ce qui compare les modèles d'embeddings à armes égales ;
- **questionnaire complet** : tous les critères et la formule de scoring, comme dans l'application ;
- **questionnaire sans étagères** : le même questionnaire, mais le moteur n'utilise aucune donnée issue des
  étagères Goodreads (genre et style par zero-shot seulement, sans complexité, rythme ni période). C'est la mesure
  **non circulaire** : en mode complet, le critère genre s'appuie en partie sur les étagères qui servent aussi à
  juger la pertinence, ce qui gonfle les scores.

Métriques : Precision@3, nDCG@3, Precision@10, MRR. Commandes : `python -m src.evaluation compare` puis `tune`.
""")
f = config.RESULTS / "eval_backends.csv"
if not f.exists():
    st.info("Aucun résultat. Lancez `python -m src.evaluation compare`.")
    st.stop()
s = pd.read_csv(f)
metric = st.radio("Métrique", ["nDCG@3", "P@3", "P@10", "MRR"], horizontal=True)
st.plotly_chart(viz.backend_bars(s, metric), width="stretch")
from src.evaluation import MODE_FR  # noqa: E402
st.dataframe(s.assign(mode=s["mode"].map(lambda m: MODE_FR.get(m, m))), hide_index=True, width="stretch")

d = config.RESULTS / "eval_details.csv"
if d.exists():
    with st.expander("Détail par profil"):
        st.dataframe(pd.read_csv(d), hide_index=True, width="stretch")
it = config.RESULTS / "iterations.csv"
if it.exists():
    st.subheader("Itérations de réglage des poids et seuils")
    st.markdown("Chaque ligne est une configuration de poids et de seuils, évaluée sur les 16 profils en "
                "français (questionnaire complet, modèle SBERT). La configuration par défaut est « v1 défaut ».")
    itd = pd.read_csv(it).drop_duplicates("iteration", keep="last")
    st.dataframe(itd[["iteration", "nDCG@3", "P@3", "P@10", "MRR", "weights", "thresholds"]],
                 hide_index=True, width="stretch")

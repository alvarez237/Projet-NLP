"""Point d'entrée : streamlit run app/streamlit_app.py"""
from pathlib import Path

import streamlit as st

ASSETS = Path(__file__).resolve().parent / "assets"
st.set_page_config(page_title="Marque-page", page_icon=":material/bookmark:", layout="wide")
st.logo(str(ASSETS / "logo.svg"), size="large", icon_image=str(ASSETS / "mark.svg"))
nav = st.navigation({
    "": [st.Page("home.py", title="Accueil", icon=":material/home:", default=True)],
    "Trouver un livre": [
        st.Page("pages/1_Questionnaire.py", title="Questionnaire", icon=":material/edit_note:"),
        st.Page("pages/2_Resultats.py", title="Résultats", icon=":material/auto_stories:"),
        st.Page("pages/4_Chatbot.py", title="Chatbot", icon=":material/forum:"),
    ],
    "Le projet": [
        st.Page("pages/3_Comment_ca_marche.py", title="Méthode", icon=":material/schema:"),
        st.Page("pages/5_Evaluation.py", title="Évaluation", icon=":material/monitoring:"),
    ],
})
nav.run()

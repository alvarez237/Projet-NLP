import streamlit as st

from common import UserProfile, record_response, shelf_html, sidebar  # noqa: E402
from src.preprocessing import word_count  # noqa: E402

rec = sidebar()
if rec is None:
    st.stop()
b = rec.books
n = f"{len(b):,}".replace(",", " ")

st.markdown(f"""
<div class="big">Dites ce que vous aimez lire.<br><em>On trouve le livre.</em></div>
<p class="lede">Décrivez une histoire, une ambiance ou un personnage. Le moteur compare votre texte aux
synopsis de {n} romans et vous en propose trois, en expliquant chaque choix.</p>
""", unsafe_allow_html=True)

# l'étagère : le roman le plus lu de chaque genre
pool = b[b["coverImg"].notna()].sort_values("numRatings", ascending=False)
st.markdown(shelf_html(pool.groupby("genre_main", sort=False).head(1).head(8), wide=True), unsafe_allow_html=True)

with st.form("quick", border=False):
    txt = st.text_area("Votre envie de lecture", height=100,
                       placeholder="Par exemple : une enquête lente dans un village de montagne, avec une "
                                   "héroïne qui revient sur les lieux de son enfance.")
    go = st.form_submit_button("Trouver mes trois livres", type="primary", icon=":material/search:")
if go:
    if word_count(txt) < 5:
        st.warning("Écrivez au moins une phrase complète.", icon=":material/edit:")
    else:
        prof = UserProfile(description=txt.strip())
        with st.spinner("Comparaison avec le catalogue…"):
            st.session_state["profile"] = prof
            st.session_state["result"] = rec.recommend(prof)
        record_response(prof, st.session_state["result"], rec, "accueil")
        st.switch_page("pages/2_Resultats.py")

st.markdown('<p class="muted" style="margin:1.8rem 0 .5rem">Pour une recherche plus précise :</p>',
            unsafe_allow_html=True)
c1, c2, _ = st.columns([1, 1, 2])
if c1.button("Questionnaire", icon=":material/edit_note:", width="stretch"):
    st.switch_page("pages/1_Questionnaire.py")
if c2.button("Chatbot", icon=":material/forum:", width="stretch"):
    st.switch_page("pages/4_Chatbot.py")

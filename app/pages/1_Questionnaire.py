import streamlit as st

from common import UserProfile, labels, lede, page_title, record_response, sidebar, step  # noqa: E402
from src.preprocessing import word_count  # noqa: E402

rec = sidebar()
if rec is None:
    st.stop()

EXAMPLE = {
    "q_desc": "J'aime les romans psychologiques qui explorent l'identité, les relations personnelles et les "
              "dilemmes moraux, en particulier les histoires avec des personnages complexes qui cachent un secret.",
    "q_expect": "Je veux être surpris par la psychologie des personnages et réfléchir après la lecture.",
    "q_genres_psychologique": True, "q_genres_contemporain": True,
    "q_themes": ["identite", "relations", "dilemmes_moraux"], "q_atmos": ["sombre", "melancolique"],
    "q_styles": ["premiere_personne"], "q_complexity": 4, "q_pace": 2, "q_imp_themes": 5,
    "q_imp_style": 2, "q_imp_atmos": 3, "q_avoid": "", "q_avoid_Fantasy": False, "q_period": "contemporain",
    "q_g_liked": "Non", "q_g_avoid": "Non",
}

for _k, _v in {"q_complexity": 3, "q_pace": 3, "q_imp_themes": 3, "q_imp_style": 3,
               "q_imp_atmos": 3, "q_age": 25}.items():
    st.session_state.setdefault(_k, _v)

page_title("Parlez-nous de vos lectures", underline="vos lectures", kicker="Questionnaire")
lede("Seule la première partie compte vraiment : plus votre description est précise, meilleures seront "
     "les propositions. Le reste affine le classement.")
if st.button("Voir un exemple rempli", type="tertiary", icon=":material/lightbulb:"):
    for k, v in EXAMPLE.items():
        st.session_state[k] = v
    st.rerun()

LIKERT = {1: "1 · légère", 2: "2", 3: "3 · sans préférence", 4: "4", 5: "5 · exigeante"}
PACE = {1: "1 · très lent", 2: "2", 3: "3 · sans préférence", 4: "4", 5: "5 · très rapide"}
IMP = {1: "1 · peu important", 2: "2", 3: "3", 4: "4", 5: "5 · essentiel"}

# ---------------------------------------------------------------- questions guidées
# hors du formulaire : la réponse « Oui » fait apparaître immédiatement une question de suivi
step(1, "Deux questions pour commencer", "questions guidées")
g1, g2 = st.columns(2)
g_liked = g1.radio("Avez-vous déjà lu un livre qui vous a vraiment marqué ?", ["Oui", "Non"],
                   index=None, horizontal=True, key="q_g_liked")
g_avoid = g2.radio("Y a-t-il des sujets que vous préférez éviter ?", ["Oui", "Non"],
                   index=None, horizontal=True, key="q_g_avoid")

with st.form("questionnaire"):
    step(2, "En vos propres mots", "la partie qui compte le plus")
    desc = st.text_area("Quels livres aimez-vous, et pourquoi ? Parlez de l'intrigue, des personnages, de ce "
                        "que vous ressentez en lisant.", key="q_desc", height=130,
                        placeholder="Une vingtaine de mots au moins. Par exemple : des huis clos familiaux où "
                                    "chacun cache quelque chose, écrits simplement, qui laissent un malaise.",
                        help="Écrivez ce que vous aimez. Ce que vous voulez éviter se règle avec la 2e question guidée : "
                             "les modèles d'embeddings gèrent mal les négations.")
    expect = st.text_area("Et pour la prochaine lecture, vous cherchez plutôt quoi ?", key="q_expect", height=70,
                          placeholder="de l'évasion, un livre qui fait réfléchir, quelque chose de drôle…")
    liked, liked_why = "", ""
    if g_liked == "Oui":
        # suivi de la question guidée 1 : le livre (critère « livre aimé ») et ce qui a plu (texte sémantique)
        titles = [""] + rec.books.sort_values("numRatings", ascending=False)["title"].tolist()
        c1, c2 = st.columns(2)
        liked = c1.selectbox("Lequel ? (tapez pour chercher)", titles, key="q_liked", placeholder="Rechercher un titre…")
        liked_why = c2.text_input("Qu'est-ce qui vous a plu dedans ?", key="q_liked_why",
                                  placeholder="la tension, le narrateur, l'époque…")

    step(3, "Vos préférences", "genres, thèmes, ambiance")
    st.markdown("Genres")
    cols = st.columns(4)
    genres = [g for n, g in enumerate(labels.GENRES)
              if cols[n % 4].checkbox(labels.fr(labels.GENRES, g), key=f"q_genres_{g}")]
    c1, c2 = st.columns(2)
    themes = c1.multiselect("Thèmes", list(labels.THEMES), key="q_themes", placeholder="Choisir un ou plusieurs thèmes",
                            format_func=lambda k: labels.fr(labels.THEMES, k))
    other = c2.text_input("Autre thème (texte libre)", key="q_other", placeholder="la mer, l'exil, la musique…")
    atmos = st.pills("Ambiance", list(labels.ATMOSPHERES), selection_mode="multi", key="q_atmos",
                     format_func=lambda k: labels.fr(labels.ATMOSPHERES, k))
    styles = st.multiselect("Style narratif (facultatif)", list(labels.STYLES), key="q_styles", placeholder="Choisir un style",
                            format_func=lambda k: labels.fr(labels.STYLES, k))
    c1, c2, c3 = st.columns(3)
    period = c1.radio("Époque", list(labels.PERIODS), key="q_period",
                      format_func=lambda k: labels.PERIODS[k])
    length = c2.radio("Longueur", list(labels.LENGTHS), key="q_length", format_func=lambda k: labels.LENGTHS[k][0])
    age = c3.number_input("Votre âge", min_value=6, max_value=110, key="q_age",
                          help="< 13 ans : livres jeunesse ; 13-17 ans : jeunesse et young adult ; 18 ans et plus : tout le catalogue.")

    step(4, "Les curseurs", "de 1 à 5")
    c1, c2 = st.columns(2)
    complexity = c1.select_slider("Complexité", options=list(LIKERT),
                                  format_func=LIKERT.get, key="q_complexity")
    pace = c2.select_slider("Rythme", options=list(PACE), format_func=PACE.get, key="q_pace")
    c1, c2, c3 = st.columns(3)
    imp_t = c1.select_slider("Importance des thèmes", options=list(IMP), format_func=IMP.get, key="q_imp_themes")
    imp_s = c2.select_slider("Importance du style", options=list(IMP), format_func=IMP.get, key="q_imp_style")
    imp_a = c3.select_slider("Importance de l'atmosphère", options=list(IMP), format_func=IMP.get, key="q_imp_atmos")

    avoid, quick = "", []
    if g_avoid == "Oui":
        # suivi de la question guidée 2 : alimente la pénalité « à éviter » du score
        step(5, "À éviter", "vous avez répondu oui")
        avoid = st.text_input("Ce que vous ne voulez pas lire, en quelques mots (violence, romance…)", key="q_avoid")
        cols = st.columns(len(labels.AVOID_QUICK))
        quick = [q for n, q in enumerate(labels.AVOID_QUICK) if cols[n].checkbox(q, key=f"q_avoid_{q}")]

    sent = st.form_submit_button("Trouver mes trois livres", type="primary", icon=":material/auto_stories:")

if sent:
    # le « pourquoi » du livre aimé est du texte libre : il rejoint la description analysée sémantiquement
    full = " ".join(x for x in [desc.strip(), expect.strip(), liked_why.strip()] if x)
    if word_count(full) < 8 and not liked and not genres and not themes:
        st.error("Décrivez vos goûts en quelques phrases ou choisissez au moins un genre ou un thème.")
        st.stop()
    if word_count(full) < 20:
        st.warning("Votre description est courte : la recommandation s'appuiera surtout sur les choix guidés.")
    prof = UserProfile(description=full, liked_book=rec.find_book(liked) if liked else None, genres=genres,
                       themes=themes, themes_other=other, atmospheres=list(atmos or []), period=period,
                       styles=styles, complexity=complexity, pace=pace, imp_themes=imp_t, imp_style=imp_s,
                       imp_atmosphere=imp_a, avoid=avoid, avoid_quick=quick, age=int(age), length=length)
    with st.spinner("Comparaison avec le catalogue…"):
        st.session_state["profile"] = prof
        st.session_state["result"] = rec.recommend(prof)
    # stockage structuré de la réponse (data/responses/responses.jsonl et .csv)
    record_response(prof, st.session_state["result"], rec, "questionnaire",
                    guided={"livre_marquant": g_liked or "sans réponse", "sujets_a_eviter": g_avoid or "sans réponse"})
    st.switch_page("pages/2_Resultats.py")

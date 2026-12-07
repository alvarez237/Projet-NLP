import streamlit as st

from common import BACKEND_FR, icon, labels, lede, mini_cards, page_title, record_response, sidebar  # noqa: E402
from src.chatbot import PreferenceChatbot  # noqa: E402

rec = sidebar()
if rec is None:
    st.stop()

page_title("Votre assistant de lecture", underline="assistant", kicker="Chatbot")
lede("Il complète le questionnaire : il reprend votre classement, l'explique, compare les livres et ajuste la "
     "recherche avec vous. Il ne choisit aucun livre lui-même : chaque proposition vient du moteur sémantique.")


def new_bot(blank: bool = False):
    """Démarre l'assistant. S'il existe déjà un classement (questionnaire, accueil), il le reprend."""
    prof = None if blank else st.session_state.get("profile")
    res = None if blank else st.session_state.get("result")
    if res is not None and len(res.get("total", [])) != len(rec.books):
        prof, res = None, None                       # classement calculé sur un autre catalogue
    bot = PreferenceChatbot(rec, prof, res)
    bot.rich = True
    st.session_state["bot"] = bot
    st.session_state["bot_backend"] = rec.backend_name
    st.session_state["bot_source"] = id(res) if res is not None else None
    st.session_state["chat"] = [{"role": "assistant", "text": bot.greeting(),
                                 "expls": res["explanations"] if bot.last_result is not None else None}]


# nouvel assistant si : premier passage, changement de modèle, ou nouveau classement produit ailleurs (questionnaire)
cur = st.session_state.get("result")
if ("bot" not in st.session_state or st.session_state.get("bot_backend") != rec.backend_name
        or (cur is not None and id(cur) != st.session_state.get("bot_source")
            and cur is not st.session_state["bot"].last_result)):
    new_bot()
bot = st.session_state["bot"]

chat_col, side_col = st.columns([3, 1], gap="large")

with chat_col:
    for m in st.session_state["chat"]:
        with st.chat_message(m["role"], avatar=":material/person:" if m["role"] == "user" else ":material/bookmark:"):
            st.markdown(m["text"])
            if m.get("expls"):
                st.markdown(mini_cards(m["expls"], rec) +
                            f'<div class="engine-note">{icon("memory")} Classement calculé par le moteur '
                            f'{BACKEND_FR[rec.backend_name]} sur {len(rec.books)} synopsis.</div>',
                            unsafe_allow_html=True)

    # réponses rapides : elles passent par le même analyseur qu'un message tapé
    sugg = bot.suggestions()
    picked = None
    if sugg:
        st.markdown('<p class="muted" style="margin:.6rem 0 .2rem">Suggestions</p>', unsafe_allow_html=True)
        picked = st.pills("Suggestions", sugg, key=f"sugg_{len(st.session_state['chat'])}",
                          label_visibility="collapsed")

msg = st.chat_input("Votre message (écrivez « aide » pour voir ce que je sais faire)") or picked
if msg:
    st.session_state["chat"].append({"role": "user", "text": msg})
    with st.spinner("Le moteur calcule…"):
        answer = bot.reply(msg)
    entry = {"role": "assistant", "text": answer}
    if bot.new_result and bot.last_result is not None:
        entry["expls"] = bot.last_result["explanations"]
        st.session_state["profile"] = bot.profile
        st.session_state["result"] = bot.last_result
        st.session_state["bot_source"] = id(bot.last_result)
        record_response(bot.profile, bot.last_result, bot.rec, "chatbot")
    st.session_state["chat"].append(entry)
    st.rerun()

with side_col:
    st.markdown("#### Votre profil")
    p = bot.profile
    origin = "repris du questionnaire, puis ajusté ici" if bot.from_questionnaire else "construit dans la conversation"
    st.markdown(f'<p class="muted" style="margin:0 0 .8rem">{origin}</p>', unsafe_allow_html=True)
    if bot.summary():
        st.markdown(f'<p class="muted" style="margin:0">Demande transmise au moteur</p>'
                    f'<p class="serif" style="font-style:italic;margin:0 0 .9rem">« {bot.reformulation()} »</p>',
                    unsafe_allow_html=True)
    rows = [("Genres", ", ".join(labels.fr(labels.GENRES, g) for g in p.genres)),
            ("Thèmes", ", ".join(labels.fr(labels.THEMES, t) for t in p.themes)),
            ("Ambiance", ", ".join(labels.fr(labels.ATMOSPHERES, a) for a in p.atmospheres)),
            ("Style", ", ".join(labels.fr(labels.STYLES, s) for s in p.styles)),
            ("À éviter", ", ".join(bot.avoid_fr)),
            ("Description", f"{len(p.description.split())} mots" if p.description else "")]
    if p.liked_book is not None:
        rows.insert(0, ("Livre de référence",
                        rec.books.loc[rec.books["book_id"] == p.liked_book, "title"].iloc[0]))
    for k, v in rows:
        st.markdown(f'<p class="muted" style="margin:0">{k}</p><p style="margin:0 0 .6rem">{v or "-"}</p>',
                    unsafe_allow_html=True)
    if bot.last_result is not None:
        st.page_link("pages/2_Resultats.py", label="Voir les fiches complètes", icon=":material/auto_stories:")
    st.page_link("pages/1_Questionnaire.py", label="Profil complet : questionnaire", icon=":material/edit_note:")
    if st.button("Nouvelle recherche", type="secondary", icon=":material/restart_alt:"):
        st.session_state.pop("profile", None)
        st.session_state.pop("result", None)
        new_bot(blank=True)
        st.rerun()

"""Page « Mon profil » : création, questionnaire de démarrage, notes et préférences floues."""
import streamlit as st

from app.catalog import all_genres, starter_films
from app.profiles import MIN_RATINGS_FOR_RECO, min_films_for, summary
from app.ui import (genre_bars, get_details, get_kb, get_store, load_app_data, movie_card, page_hero, section,
                    star_widget, stats_html, topbar)


def _select(ref):
    st.session_state["profile_ref"] = ref


def _step(n, text):
    st.markdown(f'<div class="mr-step"><i>{n}</i><span>{text}</span></div>', unsafe_allow_html=True)


def _my_profiles(store, catalog):
    profiles = store.list_profiles()
    ids = [pid for pid, _ in profiles]
    ref = st.session_state.get("profile_ref")
    current = ref[1] if ref and ref[0] == "mine" and ref[1] in ids else (ids[0] if ids else None)

    left, right = st.columns([3, 2], gap="large")
    with left:
        if ids:
            names = dict(profiles)
            pid = st.selectbox("Profil actif", ids, index=ids.index(current), format_func=names.get, key="sel_profile")
            _select(("mine", pid))
        else:
            pid = None
            st.info("Aucun profil pour l'instant : créez le vôtre pour commencer.")
    with right:
        with st.form("new_profile", clear_on_submit=True):
            name = st.text_input("Nouveau profil", placeholder="Votre prénom")
            if st.form_submit_button("Créer le profil"):
                try:
                    pid = store.create(name)
                    _select(("mine", pid))
                    st.session_state.pop("sel_profile", None)
                    st.rerun()
                except ValueError as e:
                    st.error(str(e))
    if pid is None:
        return

    ratings = store.ratings(pid)
    n, mean, liked = summary(ratings)
    stats_html([("Films notés", n), ("Films aimés (4 et plus)", liked), ("Genres préférés choisis", len(store.get(pid)["fav_genres"]))])

    if n < MIN_RATINGS_FOR_RECO:
        _onboarding(store, catalog, pid, ratings)
    else:
        st.success("Profil prêt : vous pouvez continuer à noter des films pour l'affiner.")
        _fuzzy_profile(catalog, ratings)
        with st.expander("Continuer le questionnaire (noter d'autres films)"):
            _rating_grid(store, catalog, pid, ratings, "more")
    _ratings_list(store, catalog, pid, ratings)
    with st.popover("Supprimer ce profil"):
        st.write("Cette action efface le profil et toutes ses notes.")
        if st.button("Confirmer la suppression", key="del_profile"):
            store.delete(pid)
            st.session_state.pop("profile_ref", None)
            st.session_state.pop("sel_profile", None)
            st.rerun()


def _onboarding(store, catalog, pid, ratings):
    n = len(ratings)
    st.markdown(f'<div class="mr-meter" style="--w:{min(n / MIN_RATINGS_FOR_RECO, 1) * 100:.0f}%"><i></i></div>'
                f'<span class="mr-muted">{n} / {MIN_RATINGS_FOR_RECO} films notés pour démarrer</span>', unsafe_allow_html=True)
    _step(1, "Vos genres préférés")
    saved = store.get(pid)["fav_genres"]
    chosen = st.pills("Genres", all_genres(catalog), selection_mode="multi", default=saved,
                      key=f"fav_{pid}", label_visibility="collapsed")
    if sorted(chosen or []) != saved:
        store.set_fav_genres(pid, chosen or [])
    _step(2, f"Notez au moins {MIN_RATINGS_FOR_RECO} films que vous connaissez")
    st.caption("Cliquez sur les étoiles (1 à 5). Passez les films que vous ne connaissez pas.")
    _rating_grid(store, catalog, pid, ratings, "ob")


def _rating_grid(store, catalog, pid, ratings, prefix, columns=6, per_page=12):
    """Grille de films à noter. Les films déjà montrés sont mémorisés : « D'autres films » en affiche de nouveaux."""
    key = f"page_{prefix}_{pid}"
    if key not in st.session_state:
        st.session_state[key] = {"seen": [], "current": None}
    state = st.session_state[key]
    if state["current"] is None:
        films = starter_films(catalog, k=per_page, exclude=state["seen"], max_per_genre=3)
        if len(films) < per_page:                       # il ne reste plus assez de films variés : on assouplit
            films = starter_films(catalog, k=per_page, exclude=state["seen"], max_per_genre=99)
        if films.empty:                                 # tout a été montré : on repart du début
            state["seen"] = []
            films = starter_films(catalog, k=per_page, max_per_genre=3)
        state["current"] = [int(m) for m in films["movieId"]]
    films = catalog.set_index("movieId", drop=False).loc[state["current"]]
    details = get_details(films)
    records = films.to_dict("records")
    for start in range(0, len(records), columns):
        for col, (k, row) in zip(st.columns(columns, gap="medium"), enumerate(records[start:start + columns])):
            with col:
                st.markdown(movie_card(row, details, start + k, rank=False), unsafe_allow_html=True)
                with st.container(key=f"rc_{prefix}_{pid}_{start + k}"):
                    star_widget(pid, int(row["movieId"]), f"{prefix}_star_{pid}_{int(row['movieId'])}")

    def next_page():
        state["seen"] = state["seen"] + state["current"]
        state["current"] = None

    st.button("D'autres films", key=f"more_{prefix}_{pid}", on_click=next_page)


def _fuzzy_profile(catalog, ratings):
    kb = get_kb()
    section("Mes préférences de genre")
    if kb is None:
        st.info("L'ontologie est introuvable (ontology/movierec.owl) : le profil flou est indisponible.")
        return
    by_id = catalog.set_index("movieId")["movie_idx"]
    pairs = [(int(by_id[m]), r) for m, r in ratings.items() if m in by_id.index]
    prof = kb.profile_from_ratings([p[0] for p in pairs], [p[1] for p in pairs], min_films=min_films_for(len(pairs)))
    html = genre_bars(kb.genres, prof.score, prof.mu)
    if html:
        st.caption("Part de vos films aimés dans chaque genre, et niveau flou associé (faible, moyen, élevé).")
        st.markdown(html, unsafe_allow_html=True)
    else:
        st.info("Notez quelques films du même genre pour faire apparaître vos préférences.")


def _ratings_list(store, catalog, pid, ratings):
    if not ratings:
        return
    section("Mes notes")
    by_id = catalog.set_index("movieId")
    for movie_id, note in sorted(ratings.items(), key=lambda kv: -kv[1]):
        if movie_id not in by_id.index:
            continue
        c1, c2, c3 = st.columns([6, 2, 1], vertical_alignment="center")
        c1.markdown(f"**{by_id.loc[movie_id, 'display_title']}** · {by_id.loc[movie_id, 'genres_text']}")
        c2.markdown(f'<span class="mr-score">{"★" * int(round(note))}</span> <span class="mr-muted">{note:g} / 5</span>',
                    unsafe_allow_html=True)
        if c3.button("Retirer", key=f"rm_{pid}_{movie_id}"):
            store.unrate(pid, movie_id)
            st.session_state.pop(f"ob_star_{pid}_{movie_id}", None)
            st.session_state.pop(f"more_star_{pid}_{movie_id}", None)
            st.session_state.pop(f"dlg_star_{pid}_{movie_id}", None)
            st.rerun()


def _movielens_user(catalog, ratings):
    kb = get_kb()
    if kb is None:
        st.info("L'ontologie est introuvable : impossible d'afficher les utilisateurs MovieLens.")
        return
    ref = st.session_state.get("profile_ref")
    default = int(kb.user_ids[ref[1]]) if ref and ref[0] == "ml" else int(kb.user_ids[0])
    user_id = st.number_input("Numéro d'utilisateur MovieLens (1 à 610)", int(kb.user_ids.min()), int(kb.user_ids.max()),
                              value=default, step=1)
    idx = int((kb.user_ids == user_id).nonzero()[0][0])
    _select(("ml", idx))
    mine = ratings[ratings["userId"] == user_id]
    stats_html([("Films notés", len(mine)), ("Films aimés (4 et plus)", int((mine["rating"] >= 4).sum())),
                ("Genres avec une préférence", int((~__import__("numpy").isnan(kb.pref_score[idx])).sum()))])
    section("Préférences de genre (calculées dans l'ontologie)")
    html = genre_bars(kb.genres, kb.pref_score[idx], kb.pref_mu[idx])
    st.markdown(html or "Pas assez de notes pour dégager des préférences de genre.", unsafe_allow_html=True)


def render():
    catalog, ratings = load_app_data()
    store = get_store()
    if not st.session_state.get("profile_ref") and store.list_profiles():
        _select(("mine", store.list_profiles()[0][0]))
    topbar("profil")
    page_hero("Profil et préférences", "Mon", "profil",
              "Créez votre profil, notez des films et découvrez vos préférences de genre, calculées avec des ensembles flous "
              "(faible, moyen, élevé). Vous pouvez aussi explorer le profil d'un utilisateur MovieLens.")
    with st.container(key="filters_profile"):
        mode = st.segmented_control("Source du profil", ["Mes profils", "Utilisateur MovieLens"], default="Mes profils",
                                    label_visibility="collapsed", key="profile_mode")
    if mode == "Utilisateur MovieLens":
        _movielens_user(catalog, ratings)
    else:
        _my_profiles(store, catalog)

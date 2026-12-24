"""Page « Recommandations » : top-K de films pour le profil actif, sans les films déjà notés."""
import streamlit as st

from app.catalog import all_genres
from app.profiles import MIN_RATINGS_FOR_RECO
from app.recommend import top_k
from app.ui import (active_profile, film_grid, get_engines, get_store, load_app_data, profile_label, section,
                    stats_html, topbar)


def _scores(engines, catalog, ratings, ref):
    """(score sur tous les films, méthode utilisée, nombre de films exclus) ou (None, message, 0)."""
    kb, by_id = engines["kb"], catalog.set_index("movieId")["movie_idx"]
    if ref[0] == "ml":
        user_id = int(kb.user_ids[ref[1]])
        seen = ratings[ratings["userId"] == user_id]
        seen_idx = [int(by_id[m]) for m in seen["movieId"] if m in by_id.index]
        if engines["ml"] is not None:
            method = (f"Score hybride : réseau de neurones NCF (poids {engines['alpha']:.0%}) "
                      f"et ontologie floue (poids {1 - engines['alpha']:.0%})")
            return engines["ml"].ranking(ref[1], seen_idx), method, len(seen_idx)
        method = "Mode simplifié (les scores du réseau ne sont pas pré-calculés : voir `python -m ml.precompute_scores`)"
        return (engines["cold"].score(seen_idx, seen["rating"].to_numpy()), method, len(seen_idx))
    store = get_store()
    if not store.exists(ref[1]):
        return None, "Ce profil n'existe plus : choisissez-en un dans l'onglet « Mon profil ».", 0
    mine = store.ratings(ref[1])
    pairs = [(int(by_id[m]), r) for m, r in mine.items() if m in by_id.index]
    if len(pairs) < MIN_RATINGS_FOR_RECO:
        return None, (f"Notez au moins {MIN_RATINGS_FOR_RECO} films dans l'onglet « Mon profil » "
                      f"({len(pairs)} pour l'instant)."), 0
    method = ("Nouveau profil : similarité entre films (notes de MovieLens), préférences de genre de l'ontologie, "
              "qualité des films et genres choisis au questionnaire")
    score = engines["cold"].score([p[0] for p in pairs], [p[1] for p in pairs], store.get(ref[1])["fav_genres"])
    return score, method, len(pairs)


def render():
    topbar()
    section("Recommandations")
    ref = active_profile()
    if not ref or profile_label() is None:
        st.info("Choisissez d'abord un profil dans l'onglet « Mon profil » : le vôtre, ou un utilisateur MovieLens.")
        return
    engines = get_engines()
    if engines is None:
        st.error("L'ontologie est introuvable (ontology/movierec.owl) : impossible de recommander.")
        return
    catalog, ratings = load_app_data()
    score, method, n_excluded = _scores(engines, catalog, ratings, ref)
    if score is None:
        st.info(method)
        return

    c1, c2 = st.columns([3, 2], vertical_alignment="bottom")
    genre = c1.selectbox("Genre", ["Tous les genres"] + all_genres(catalog), key="r_genre")
    k = c2.slider("Nombre de films", 5, 30, 10, key="r_k")
    result = top_k(score, catalog, k=k, genre=None if genre == "Tous les genres" else genre)
    stats_html([("Films déjà notés (exclus)", n_excluded), ("Films proposés", len(result))])
    st.caption(f"Profil : {profile_label()}. {method}.")
    if result.empty:
        st.info("Aucun film à proposer dans ce genre.")
        return
    result["note"] = [f"N°{i} · score {v:.2f}" for i, v in enumerate(result["score"], 1)]
    film_grid(result, f"reco_{ref[0]}", columns=5, note="note")

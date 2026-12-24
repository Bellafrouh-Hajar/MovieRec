"""Page « Recommandations » : top-K de films pour le profil actif, avec la raison de chaque recommandation."""
from html import escape

import numpy as np
import pandas as pd
import streamlit as st

from app.catalog import all_genres
from app.explanations import LABELS, percentile
from app.profiles import MIN_RATINGS_FOR_RECO, min_films_for
from app.recommend import top_k
from app.ui import (active_profile, film_dialog, get_details, get_engines, get_store, load_app_data, movie_card,
                    page_hero, profile_label, topbar)


def _context(engines, catalog, ratings, ref):
    """
    Tout ce qu'il faut pour recommander ET expliquer :
    dict(score, method, n_excluded, prefs, liked, pct, uses_network) ou dict(message=...) si impossible.
    """
    kb, by_id = engines["kb"], catalog.set_index("movieId")["movie_idx"]
    if ref[0] == "ml":
        user_id = int(kb.user_ids[ref[1]])
        seen = ratings[ratings["userId"] == user_id]
        seen_idx = [int(by_id[m]) for m in seen["movieId"] if m in by_id.index]
        liked = [int(by_id[m]) for m in seen[seen["rating"] >= 4]["movieId"] if m in by_id.index]
        prefs = kb.user_prefs(ref[1])
        ml = engines["ml"]
        if ml is not None:
            method = (f"Score hybride : réseau de neurones NCF (poids {engines['alpha']:.0%}) "
                      f"et ontologie floue (poids {1 - engines['alpha']:.0%})")
            score = ml.ranking(ref[1], seen_idx)
            dl = np.full(kb.n_movies, np.nan)
            dl[ml.cand] = ml.hybrid.dl[ref[1]]
            pct = percentile(dl, ~np.isnan(score))
            return dict(score=score, method=method, n_excluded=len(seen_idx), prefs=prefs, liked=liked, pct=pct,
                        uses_network=True)
        method = "Mode simplifié (scores du réseau absents : lancez `python -m ml.precompute_scores`)"
        score = engines["cold"].score(seen_idx, seen["rating"].to_numpy())
        return dict(score=score, method=method, n_excluded=len(seen_idx), prefs=prefs, liked=liked,
                    pct=percentile(score, ~np.isnan(score)), uses_network=False)

    store = get_store()
    if not store.exists(ref[1]):
        return dict(message="Ce profil n'existe plus : choisissez-en un dans l'onglet « Mon profil ».")
    mine = store.ratings(ref[1])
    pairs = [(int(by_id[m]), r) for m, r in mine.items() if m in by_id.index]
    if len(pairs) < MIN_RATINGS_FOR_RECO:
        return dict(message=f"Notez au moins {MIN_RATINGS_FOR_RECO} films dans l'onglet « Mon profil » "
                            f"({len(pairs)} pour l'instant).")
    movie_idx, values = [p[0] for p in pairs], [p[1] for p in pairs]
    method = ("Nouveau profil : similarité entre films (notes de MovieLens), préférences de genre de l'ontologie, "
              "qualité des films et genres choisis au questionnaire. Le réseau de neurones n'est pas utilisé.")
    score = engines["cold"].score(movie_idx, values, store.get(ref[1])["fav_genres"])
    prefs = engines["kb"].profile_from_ratings(movie_idx, values, min_films=min_films_for(len(pairs)))
    return dict(score=score, method=method, n_excluded=len(pairs), prefs=prefs,
                liked=[m for m, r in pairs if r >= 4], pct=percentile(score, ~np.isnan(score)), uses_network=False)


def _why_popover(row, why):
    with st.popover("Pourquoi ?"):
        st.markdown(f'<div class="rc-pop-title">{escape(row["display_title"])}</div>', unsafe_allow_html=True)
        if why.reasons:
            st.markdown("".join(f'<div class="rc-reason"><i>{d * 100:.0f} %</i><span>{escape(sentence[0].upper() + sentence[1:])}.</span></div>'
                                for _, d, sentence in why.reasons), unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="rc-reason"><span>{escape(why.text)}</span></div>', unsafe_allow_html=True)
        st.caption("Degré de chaque règle floue. Une règle est retenue à partir de 50 %, trois raisons au plus.")
        st.markdown("".join(
            f'<div class="rc-bar{"" if d >= 0.5 else " off"}"><span>{escape(LABELS[n])}</span>'
            f'<div class="t"><i style="--w:{d * 100:.0f}%"></i></div><em>{d * 100:.0f} %</em></div>'
            for n, d in sorted(why.degrees.items(), key=lambda kv: -kv[1]) if n in LABELS), unsafe_allow_html=True)


def _grid(result, whys, prefix, columns=5):
    details = get_details(result)
    records = result.to_dict("records")
    top = max(float(result["score"].max()), 1e-9)
    for start in range(0, len(records), columns):
        for col, (k, row) in zip(st.columns(columns, gap="medium"), enumerate(records[start:start + columns])):
            i = start + k
            with col:
                rel = max(0.0, min(100.0, float(row["score"]) / top * 100))
                why = whys[int(row["movie_idx"])]
                tags = (f'<span class="rc-tag">{escape(why.labels[0])}</span>' if why.labels
                        else '<span class="rc-tag soft">Qualité du film</span>')
                if len(why.labels) > 1:
                    tags += f'<span class="rc-tag soft" style="flex:none">+{len(why.labels) - 1}</span>'
                st.markdown(movie_card(row, details, i, tags=tags, rel=rel), unsafe_allow_html=True)
                with st.container(key=f"rc_{prefix}_{i}"):
                    left, right = st.columns(2)
                    with left:
                        _why_popover(row, whys[int(row["movie_idx"])])
                    with right:
                        if st.button("Fiche", key=f"{prefix}_{row['movie_idx']}"):
                            film_dialog(int(row["movie_idx"]))


def render():
    topbar("recommandations")
    ref = active_profile()
    if not ref or profile_label() is None:
        st.info("Choisissez d'abord un profil dans l'onglet « Mon profil » : le vôtre, ou un utilisateur MovieLens.")
        return
    engines = get_engines()
    if engines is None:
        st.error("L'ontologie est introuvable (ontology/movierec.owl) : impossible de recommander.")
        return
    catalog, ratings = load_app_data()
    ctx = _context(engines, catalog, ratings, ref)
    if "message" in ctx:
        st.info(ctx["message"])
        return

    with st.container(key="filters_reco"):
        c1, c2 = st.columns([3, 2], vertical_alignment="bottom")
        genre = c1.selectbox("Genre", ["Tous les genres"] + all_genres(catalog), key="r_genre")
        k = c2.slider("Nombre de films", 5, 30, 10, key="r_k")
    result = top_k(ctx["score"], catalog, k=k, genre=None if genre == "Tous les genres" else genre)

    page_hero("Recommandations personnalisées", "Sélection pour", profile_label(), ctx["method"],
              [(ctx["n_excluded"], "films déjà notés, exclus"), (len(result), "films proposés"),
               ("Hybride NCF + ontologie" if ctx["uses_network"] else "Démarrage à froid", "moteur")])
    if result.empty:
        st.info("Aucun film à proposer dans ce genre.")
        return
    whys = engines["explainer"].explain_many(ctx["prefs"], result["movie_idx"], ctx["pct"], ctx["liked"],
                                             ctx["uses_network"])
    st.caption("Le cercle indique l'affinité relative : 100 correspond au meilleur film de la liste.")
    _grid(result, whys, f"reco_{ref[0]}")

"""Cas limites (J13) : entrées vides, absurdes ou extrêmes. Utilise le monde fictif de conftest.py (aucune donnée requise)."""
import json

import numpy as np
import pytest

from app import catalog as cat
from app.explanations import percentile
from app.profiles import ProfileStore, min_films_for, summary
from app.recommend import MovieLensRecommender, top_k, zscore

# ------------------------------------------------------------------ catalogue


def test_catalog_built_from_fictive_data(mini_world):
    _, catalog, *_ = mini_world
    assert len(catalog) == 80
    assert catalog.loc[catalog["movie_idx"] == 0, "genres"].iloc[0] == []          # film sans genre
    assert (catalog["n_ratings"] > 0).all()


def test_search_empty_and_unknown(mini_world):
    _, catalog, *_ = mini_world
    assert len(cat.search(catalog)) == len(catalog)                                 # aucun critère : tout
    assert cat.search(catalog, text="zzzzintrouvable").empty
    assert cat.search(catalog, text="   ").shape[0] == len(catalog)                  # espaces seuls


def test_search_ignores_accents_and_case(mini_world):
    _, catalog, *_ = mini_world
    assert len(cat.search(catalog, text="NUMÉRO 12")) == len(cat.search(catalog, text="numero 12")) >= 1


def test_search_year_range_without_result(mini_world):
    _, catalog, *_ = mini_world
    assert cat.search(catalog, year_range=(1800, 1850)).empty


def test_paginate_out_of_range_pages(mini_world):
    _, catalog, *_ = mini_world
    page, pages = cat.paginate(catalog, 999, page_size=20)
    assert pages == 4 and len(page) == 20 and page.iloc[0]["movie_idx"] == 60       # page trop grande : dernière
    page, _ = cat.paginate(catalog, 0, page_size=20)
    assert page.iloc[0]["movie_idx"] == 0                                           # page 0 : première
    empty, pages = cat.paginate(catalog.iloc[0:0], 1)
    assert pages == 1 and empty.empty                                               # liste vide : une page vide


def test_shelf_unknown_kind_raises(mini_world):
    _, catalog, *_ = mini_world
    with pytest.raises(ValueError):
        cat.shelf(catalog, "inconnu")


def test_similar_films_of_film_without_genre_is_empty(mini_world):
    _, catalog, *_ = mini_world
    assert cat.similar_films(catalog, 0).empty


def test_rating_distribution_unknown_film(mini_world):
    _, _, ratings, *_ = mini_world
    dist = cat.rating_distribution(ratings, 999999)
    assert len(dist) == 10 and dist.sum() == 0


@pytest.mark.parametrize("raw,expected", [
    ("Shawshank Redemption, The (1994)", "The Shawshank Redemption"),
    ("Amelie (Fabuleux destin d'Amélie Poulain, Le) (2001)", "Amelie"),
    ("Sans année", "Sans année"),
    ("(1995)", ""),
])
def test_display_title_edge_cases(raw, expected):
    assert cat.display_title(raw) == expected


def test_missing_links_file_gives_empty_table(tmp_path):
    links = cat.load_links(tmp_path)
    assert links.empty and list(links.columns) == ["movieId", "imdbId", "tmdbId"]


# ------------------------------------------------------------------ profils


def test_profile_name_validation(tmp_path):
    store = ProfileStore(tmp_path / "p.json")
    for bad in ["", "   ", "x" * 41]:
        with pytest.raises(ValueError):
            store.create(bad)
    store.create("Hajar")
    with pytest.raises(ValueError):
        store.create("  hajar ")                                                    # doublon (casse et espaces ignorés)
    assert [n for _, n in store.list_profiles()] == ["Hajar"]


@pytest.mark.parametrize("bad", [0, 0.0, 5.5, -1, 3.3, 4.75])
def test_rating_rejected_outside_scale(tmp_path, bad):
    store = ProfileStore(tmp_path / "p.json")
    pid = store.create("Hiba")
    with pytest.raises(ValueError):
        store.rate(pid, 100, bad)
    assert store.ratings(pid) == {}


def test_unknown_profile(tmp_path):
    store = ProfileStore(tmp_path / "p.json")
    with pytest.raises(KeyError):
        store.get("inexistant")
    assert not store.exists("inexistant")
    store.delete("inexistant")                                                      # sans effet, sans erreur


def test_corrupt_profile_file_is_ignored(tmp_path):
    path = tmp_path / "p.json"
    path.write_text("{ ceci n'est pas du JSON", encoding="utf-8")
    store = ProfileStore(path)
    assert store.list_profiles() == []
    pid = store.create("Nouveau")                                                   # le fichier est réécrit proprement
    assert json.loads(path.read_text(encoding="utf-8"))["profiles"][pid]["name"] == "Nouveau"


def test_ratings_survive_between_store_instances(tmp_path):
    path = tmp_path / "sous" / "dossier" / "p.json"                                 # le dossier n'existe pas encore
    pid = ProfileStore(path).create("Persistant")
    ProfileStore(path).rate(pid, 101, 4.5)
    other = ProfileStore(path)
    other.rate(pid, 101, 2.0)                                                       # une nouvelle note remplace l'ancienne
    assert other.ratings(pid) == {101: 2.0}
    other.unrate(pid, 101)
    other.unrate(pid, 101)                                                          # retirer deux fois : sans erreur
    assert other.ratings(pid) == {}


def test_summary_and_min_films():
    assert summary({}) == (0, None, 0)
    assert summary({1: 5.0, 2: 3.0}) == (2, 4.0, 1)
    assert min_films_for(0) == 2 and min_films_for(19) == 2 and min_films_for(20) == 3


# ------------------------------------------------------------------ base de connaissances


def test_profile_from_no_ratings_is_empty(mini_world):
    kb = mini_world[3]
    assert np.isnan(kb.profile_from_ratings([], []).score).all()


def test_profile_with_only_disliked_films_is_empty(mini_world):
    kb = mini_world[3]
    assert np.isnan(kb.profile_from_ratings(list(range(1, 15)), [1.0] * 14).score).all()


def test_profile_for_film_without_genre_is_empty(mini_world):
    kb = mini_world[3]
    assert np.isnan(kb.profile_from_ratings([0, 0, 0, 0], [5, 5, 5, 5]).score).all()


def test_profile_memberships_sum_to_one(mini_world):
    kb = mini_world[3]
    p = kb.profile_from_ratings(list(range(1, 40)), [5.0] * 39, min_films=2)
    known = p.known()
    assert known.any()
    assert np.allclose(p.mu[known].sum(axis=1), 1.0)                                 # partition de Ruspini


def test_known_marks_only_existing_preferences(mini_world):
    kb = mini_world[3]
    assert kb.user_prefs(0).known().any()                                              # utilisateur normal
    assert not kb.profile_from_ratings([], []).known().any()                           # profil vide


# ------------------------------------------------------------------ recommandations


def test_zscore_constant_vector_is_finite():
    assert np.isfinite(zscore(np.ones(10))).all()
    assert np.allclose(zscore(np.ones(10)), 0.0)


def test_cold_start_with_empty_profile(mini_world):
    _, catalog, _, _, cold, _ = mini_world
    score = cold.score([], [])
    assert np.isfinite(score[~np.isnan(score)]).all()
    assert len(top_k(score, catalog, 10)) == 10                                      # recommande par la qualité


def test_cold_start_never_returns_rated_films(mini_world):
    _, catalog, _, _, cold, _ = mini_world
    rated = [3, 4, 5, 6, 7, 8]
    score = cold.score(rated, [5.0] * 6)
    assert np.isnan(score[rated]).all()
    assert not set(top_k(score, catalog, 50)["movie_idx"]) & set(rated)


def test_cold_start_with_only_low_ratings(mini_world):
    _, catalog, _, _, cold, _ = mini_world
    score = cold.score([3, 4, 5], [1.0, 1.0, 1.0])
    assert len(top_k(score, catalog, 10)) == 10 and np.isfinite(np.nanmax(score))


def test_favorite_genres_raise_matching_films(mini_world):
    _, catalog, _, _, cold, _ = mini_world
    base = top_k(cold.score([], []), catalog, 20)
    fav = top_k(cold.score([], [], fav_genres=["Horror"]), catalog, 20)
    count = lambda t: sum("Horror" in g for g in t["genres"])  # noqa: E731
    assert count(fav) > count(base)


def test_unknown_favorite_genre_is_ignored(mini_world):
    _, _, _, _, cold, _ = mini_world
    a = cold.score([], [])
    b = cold.score([], [], fav_genres=["GenreQuiNExistePas"])
    assert np.allclose(a, b, equal_nan=True)


def test_top_k_larger_than_pool_and_empty_genre(mini_world):
    _, catalog, _, _, cold, _ = mini_world
    score = cold.score([], [])
    assert len(top_k(score, catalog, 10_000)) == int((~np.isnan(score)).sum())
    assert top_k(score, catalog, 10, genre="GenreQuiNExistePas").empty


def test_movielens_user_without_preferences(mini_world):
    _, catalog, _, kb, _, _ = mini_world
    kb.pref_score[5], kb.pref_n[5], kb.pref_share[5], kb.pref_avg[5] = np.nan, np.nan, np.nan, np.nan
    kb.pref_mu[5] = np.nan                                                            # utilisateur « 214, 442, 508 » du vrai jeu
    dl = np.random.default_rng(0).normal(size=(kb.n_users, kb.n_movies))
    rec = MovieLensRecommender(kb, dl, np.arange(kb.n_movies), alpha=0.9)
    ranking = rec.ranking(5, exclude_movie_idx=[1, 2])
    assert np.isnan(ranking[[1, 2]]).all()
    assert np.isfinite(ranking[3:]).all()                                              # pas de NaN parasites


def test_movielens_non_candidate_films_are_excluded(mini_world):
    _, _, _, kb, _, _ = mini_world
    dl = np.random.default_rng(1).normal(size=(kb.n_users, 40))
    rec = MovieLensRecommender(kb, dl, np.arange(40), alpha=0.9)
    ranking = rec.ranking(0, [])
    assert np.isfinite(ranking[:40]).all() and np.isnan(ranking[40:]).all()


# ------------------------------------------------------------------ explications


def test_percentile_with_no_valid_film():
    assert (percentile(np.array([1.0, 2.0]), np.array([False, False])) == 0).all()
    assert (percentile(np.array([np.nan, 5.0]), np.array([True, True])) == [0, 0]).all()


def test_explanation_without_any_liked_film(mini_world):
    _, catalog, _, kb, cold, ex = mini_world
    prefs = kb.profile_from_ratings([], [])
    why = ex.explain(prefs, 10, 0.5, [], uses_network=False)
    assert why.reasons == [] and "qualité" in why.text
    assert "réseau" not in why.text


def test_explanation_fallback_mentions_network_only_when_used(mini_world):
    _, _, _, kb, _, ex = mini_world
    prefs = kb.profile_from_ratings([], [])
    assert "réseau de neurones" in ex.explain(prefs, 10, 0.5, [], uses_network=True).text


def test_explanations_are_bounded_for_every_film(mini_world):
    _, catalog, _, kb, cold, ex = mini_world
    liked = [3, 4, 5, 6, 7, 8, 9, 11]
    prefs = kb.profile_from_ratings(liked, [5.0] * len(liked), min_films=2)
    for movie in range(kb.n_movies):
        why = ex.explain(prefs, movie, 0.9, liked, uses_network=True)
        assert len(why.reasons) <= 3
        assert all(0.5 <= deg <= 1.0 for _, deg, _ in why.reasons)
        assert all(0.0 <= d <= 1.0 for d in why.degrees.values())


def test_explanation_for_film_already_liked_does_not_cite_itself(mini_world):
    _, _, _, kb, _, ex = mini_world
    liked = [3, 4, 5, 6]
    prefs = kb.profile_from_ratings(liked, [5.0] * 4, min_films=2)
    why = ex.explain(prefs, 3, 0.5, liked, uses_network=False)
    title = kb.title(3)
    assert all(title not in sentence for name, _, sentence in why.reasons if name == "coappreciation")


def test_new_profile_never_gets_network_rules(mini_world):
    _, _, _, kb, _, ex = mini_world
    liked = [3, 4, 5, 6, 7, 8]
    prefs = kb.profile_from_ratings(liked, [5.0] * 6, min_films=2)
    for movie in range(kb.n_movies):
        why = ex.explain(prefs, movie, 1.0, liked, uses_network=False)                # percentile maximal
        assert why.degrees["modele_dl"] == 0.0 and why.degrees["decouverte"] == 0.0
        assert not {"modele_dl", "decouverte"} & {n for n, _, _ in why.reasons}


def test_at_most_three_reasons_even_when_every_rule_fires(mini_world, monkeypatch):
    _, _, _, kb, _, ex = mini_world
    prefs = kb.profile_from_ratings([3, 4, 5], [5.0] * 3, min_films=2)
    every_rule = {"genre_favori": 1.0, "genre_modere": 1.0, "films_similaires": 1.0,
                  "decouverte": 1.0, "modele_dl": 1.0, "populaire": 1.0}
    monkeypatch.setattr(ex.base, "evaluate_rules", lambda *a, **k: (dict(every_rule), {}))
    monkeypatch.setattr(ex.base, "_sentence", lambda name, *a, **k: f"règle {name}")
    why = ex.explain(prefs, 10, 1.0, [3, 4, 5], uses_network=True)
    assert len(why.reasons) == 3

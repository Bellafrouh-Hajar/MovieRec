"""Tests du moteur de recommandation (J10)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.recommend import ColdStartRecommender, MovieLensRecommender, top_k, zscore  # noqa: E402

pytestmark = pytest.mark.skipif(
    not ((ROOT / "data" / "processed" / "movies_clean.csv").exists() and (ROOT / "ontology" / "movierec.owl").exists()),
    reason="données ou ontologie absentes")


@pytest.fixture(scope="module")
def world():
    from app.catalog import load_catalog, load_ratings
    from ml.knowledge import KnowledgeBase
    ratings = load_ratings(ROOT)
    catalog = load_catalog(ROOT, ratings)
    kb = KnowledgeBase.from_ontology(ROOT / "ontology" / "movierec.owl")
    return kb, catalog, ratings, ColdStartRecommender(kb, catalog, ratings)


def _profile(catalog, genre, n=8, skip=15):
    """n films connus du genre (on saute les plus populaires de tous, trop généralistes), tous notés 5."""
    films = catalog[catalog["genres"].apply(lambda g: genre in g)].sort_values("n_ratings", ascending=False).iloc[skip:skip + n]
    return films["movie_idx"].to_numpy(), np.full(n, 5.0)


def test_zscore():
    z = zscore(np.array([1.0, 2.0, 3.0, 100.0]), mask=np.array([True, True, True, False]))
    assert z[:3].mean() == pytest.approx(0, abs=1e-9)


def test_never_recommends_rated_films(world):
    kb, catalog, ratings, cold = world
    idx, r = _profile(catalog, "Action")
    s = cold.score(idx, r)
    assert np.isnan(s[idx]).all()
    top = top_k(s, catalog, k=20)
    assert not set(top["movie_idx"]) & set(idx)
    assert top["score"].is_monotonic_decreasing


def test_only_films_with_enough_ratings(world):
    kb, catalog, ratings, cold = world
    idx, r = _profile(catalog, "Comedy")
    top = top_k(cold.score(idx, r), catalog, k=50)
    assert (top["n_ratings"] >= 20).all()


def test_genre_filter(world):
    kb, catalog, ratings, cold = world
    idx, r = _profile(catalog, "Comedy")
    top = top_k(cold.score(idx, r), catalog, k=15, genre="Horror")
    assert len(top) == 15 and all("Horror" in g for g in top["genres"])


def test_profile_changes_recommendations(world):
    kb, catalog, ratings, cold = world
    a = top_k(cold.score(*_profile(catalog, "Animation")), catalog, k=10)
    b = top_k(cold.score(*_profile(catalog, "Horror")), catalog, k=10)
    assert len(set(a["movie_idx"]) & set(b["movie_idx"])) <= 3
    share = a["genres"].apply(lambda g: "Animation" in g or "Children" in g).mean()
    assert share >= 0.5                                    # un profil « animation » reçoit surtout de l'animation / enfants


def test_disliked_films_push_similar_films_down(world):
    kb, catalog, ratings, cold = world
    idx, _ = _profile(catalog, "Horror", n=6)
    loved = cold.score(idx, np.full(6, 5.0))
    hated = cold.score(idx, np.full(6, 1.0))
    horror = lambda sc: top_k(sc, catalog, 30)["genres"].apply(lambda g: "Horror" in g).sum()  # noqa: E731
    assert horror(loved) > horror(hated)


def test_favourite_genres_bonus(world):
    kb, catalog, ratings, cold = world
    idx, r = _profile(catalog, "Drama", n=5)
    plain = top_k(cold.score(idx, r), catalog, k=10)
    fav = top_k(cold.score(idx, r, fav_genres=["Documentary"]), catalog, k=10)
    count = lambda df: df["genres"].apply(lambda g: "Documentary" in g).sum()  # noqa: E731
    assert count(fav) >= count(plain)


def test_empty_profile_still_works(world):
    kb, catalog, ratings, cold = world
    top = top_k(cold.score([], [], ["Sci-Fi"]), catalog, k=10)
    assert len(top) == 10


def test_movielens_recommender_excludes_seen_and_respects_alpha(world):
    kb, catalog, ratings, cold = world
    rng = np.random.default_rng(0)
    cand = np.sort(rng.choice(kb.n_movies, 500, replace=False))
    dl = rng.normal(size=(kb.n_users, 500))
    rec = MovieLensRecommender(kb, dl, cand, alpha=1.0)
    seen = list(cand[:30])
    s = rec.ranking(3, seen)
    assert np.isnan(s[seen]).all()
    assert np.isnan(np.delete(s, cand)).all()               # hors candidats : NaN
    best = top_k(s, catalog, k=1)["movie_idx"].iloc[0]
    expected = cand[30:][np.argmax(dl[3][30:])]
    assert best == expected                                  # α = 1 : classement du réseau seul

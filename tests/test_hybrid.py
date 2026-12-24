"""Tests du score hybride et de la base de connaissances (données synthétiques)."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ml.hybrid import VARIANTS, HybridRecommender, blend, semantic_scores  # noqa: E402
from ml.knowledge import KnowledgeBase  # noqa: E402


def make_kb():
    genres = ["Action", "Comedy", "Drama"]
    gm = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0]], dtype=float)
    score = np.array([[0.6, 0.1, np.nan], [np.nan, 0.5, 0.4]])
    n = np.array([[10, 4, np.nan], [np.nan, 8, 6]])
    mu = np.full((2, 3, 3), np.nan)
    mu[0, 0] = [0, 0, 1]; mu[0, 1] = [0.5, 0.5, 0]
    mu[1, 1] = [0, 0.5, 0.5]; mu[1, 2] = [0, 1, 0]
    avg = np.array([[4.2, 3.0, np.nan], [np.nan, 4.0, 3.5]])
    return KnowledgeBase(genres, gm, list("abcd"), [2000] * 4, [1, 2, 3, 4], [1, 2],
                         score, n, n / 20, avg, mu, 0.11, 0.25)


def make_setup(kb):
    return {"cand": np.arange(4), "pop": np.array([10., 20., 30., 40.])}


@pytest.mark.parametrize("mode", ["zscore", "rang"])
def test_alpha_one_equals_dl(mode):
    dl = np.random.default_rng(0).normal(size=(2, 4))
    sem = semantic_scores(make_kb(), make_setup(make_kb()))
    assert (np.argsort(-blend(1.0, dl, sem, mode=mode), 1) == np.argsort(-dl, 1)).all()


def test_invalid_mode():
    with pytest.raises(ValueError):
        blend(0.5, np.zeros((1, 2)), np.zeros((1, 2)), mode="x")


def test_alpha_zero_follows_semantic():
    kb = make_kb(); setup = make_setup(kb)
    dl = np.random.default_rng(1).normal(size=(2, 4))
    sem = semantic_scores(kb, setup, "degre")
    out = blend(0.0, dl, sem, setup["pop"], mode="rang")
    assert np.argmax(out[0]) == np.argmax(sem[0])


@pytest.mark.parametrize("variant", VARIANTS)
def test_semantic_shape_and_finite(variant):
    kb = make_kb()
    sem = semantic_scores(kb, make_setup(kb), variant)
    assert sem.shape == (2, 4) and np.isfinite(sem).all()


def test_semantic_prefers_liked_genre():
    kb = make_kb()
    sem = semantic_scores(kb, make_setup(kb), "degre")
    assert sem[0, 0] > sem[0, 2]          # user 0 aime Action, pas Drama


def test_invalid_alpha_and_variant():
    with pytest.raises(ValueError):
        blend(1.5, np.zeros((1, 2)), np.zeros((1, 2)))
    with pytest.raises(ValueError):
        semantic_scores(make_kb(), make_setup(make_kb()), "inconnue")


def test_recommender_excludes_seen():
    kb = make_kb(); setup = make_setup(kb)
    rec = HybridRecommender(kb, setup, np.random.default_rng(2).normal(size=(2, 4)), alpha=0.5)
    assert 0 not in rec.recommend(0, [0], k=3)


def test_profile_from_ratings_matches_definition():
    kb = make_kb()
    # films 0 (Action) x3 aimés, film 1 (Comedy) x3 non aimés -> Action 100 % des aimés
    movies = [0, 0, 0, 1, 1, 1]; ratings = [5, 5, 4, 2, 2, 1]
    # on répète les indices : 3 films notés par genre (min_films = 3)
    p = kb.profile_from_ratings(movies, ratings, min_films=3)
    assert p.score[0] == pytest.approx(1.0)
    assert np.isnan(p.score[1])           # Comedy : aucun film aimé
    assert p.mu[0, 2] == pytest.approx(1.0)


def test_profile_below_min_films_is_empty():
    p = make_kb().profile_from_ratings([0, 0], [5, 5], min_films=3)
    assert np.isnan(p.score).all()


def test_integration_ontology_light():
    owl = ROOT / "ontology" / "movierec_light.owl"
    if not owl.exists():
        pytest.skip("movierec_light.owl absent")
    kb = KnowledgeBase.from_ontology(owl)
    assert kb.n_genres == 19 and kb.n_movies > 0
    assert np.isfinite(kb.pref_score).any()

"""Tests des explications de l'application (J11)."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.explanations import LABELS, AppExplainer, percentile  # noqa: E402
from app.recommend import ColdStartRecommender, top_k  # noqa: E402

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
    cold = ColdStartRecommender(kb, catalog, ratings)
    return kb, catalog, cold, AppExplainer(kb, catalog, cold)


def _scifi_profile(catalog, n=10):
    films = catalog[catalog["genres"].apply(lambda g: "Sci-Fi" in g)].sort_values("n_ratings", ascending=False).iloc[5:5 + n]
    return films["movie_idx"].to_numpy(), np.full(n, 5.0)


def test_percentile():
    p = percentile(np.array([3.0, 1.0, 2.0, 9.0]), np.array([True, True, True, False]))
    assert list(p) == [1.0, 0.0, 0.5, 0.0]


def test_new_profile_explanations(world):
    kb, catalog, cold, ex = world
    idx, r = _scifi_profile(catalog)
    score = cold.score(idx, r)
    top = top_k(score, catalog, 10)
    prefs = kb.profile_from_ratings(idx, r, min_films=2)
    pct = percentile(score, ~np.isnan(score))
    why = ex.explain_many(prefs, top["movie_idx"], pct, list(idx), uses_network=False)
    assert len(why) == 10
    for w in why.values():
        assert 0 <= len(w.reasons) <= 3
        assert all(deg >= 0.5 for _, deg, _ in w.reasons)
        assert "réseau" not in w.text and "modèle" not in w.text.lower()     # le réseau n'a pas servi
        assert set(w.degrees) >= set(LABELS) - {"decouverte", "modele_dl"}
    assert sum(len(w.reasons) > 0 for w in why.values()) >= 8                # presque toutes ont une raison
    assert any("coappreciation" in [n for n, _, _ in w.reasons] for w in why.values())


def test_coappreciation_names_a_film_the_user_liked(world):
    kb, catalog, cold, ex = world
    idx, r = _scifi_profile(catalog)
    top = top_k(cold.score(idx, r), catalog, 10)
    prefs = kb.profile_from_ratings(idx, r, min_films=2)
    titles = {kb.title(int(i)) for i in idx}
    for m in top["movie_idx"]:
        w = ex.explain(prefs, int(m), 0.99, list(idx), uses_network=False)
        for name, _, sentence in w.reasons:
            if name == "coappreciation":
                assert any(f"« {t} »" in sentence for t in titles)


def test_network_rules_for_movielens_users(world):
    kb, catalog, cold, ex = world
    prefs = kb.user_prefs(0)
    film = int(catalog.sort_values("n_ratings", ascending=False)["movie_idx"].iloc[0])
    w = ex.explain(prefs, film, 0.99, [], uses_network=True)
    assert w.degrees["modele_dl"] == pytest.approx(1.0)
    assert any(n == "modele_dl" for n, _, _ in w.reasons) or len(w.reasons) == 3
    low = ex.explain(prefs, film, 0.10, [], uses_network=True)
    assert low.degrees["modele_dl"] == 0.0


def test_fallback_sentence(world):
    kb, catalog, cold, ex = world
    nobody = kb.profile_from_ratings([], [])
    obscure = int(catalog[catalog["n_ratings"] >= 20].sort_values("n_ratings")["movie_idx"].iloc[0])
    assert "réseau de neurones" in ex.explain(nobody, obscure, 0.0, [], uses_network=True).text
    assert "qualité" in ex.explain(nobody, obscure, 0.0, [], uses_network=False).text

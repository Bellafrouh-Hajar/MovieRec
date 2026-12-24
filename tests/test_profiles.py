"""Tests du stockage des profils (J9)."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.profiles import ProfileStore, min_films_for, summary  # noqa: E402


@pytest.fixture
def store(tmp_path):
    return ProfileStore(tmp_path / "data" / "profiles.json")


def test_create_and_list(store):
    a = store.create("  Hiba  ")
    b = store.create("Hajar")
    names = dict(store.list_profiles())
    assert names[a] == "Hiba" and names[b] == "Hajar"
    assert store.list_profiles()[0][1] == "Hajar"                 # le plus récent d'abord


def test_create_rejects_empty_duplicate_and_long_names(store):
    store.create("Hiba")
    for bad in ["", "   ", "hiba", "x" * 41]:
        with pytest.raises(ValueError):
            store.create(bad)


def test_rate_unrate_and_persistence(store, tmp_path):
    pid = store.create("Hiba")
    store.rate(pid, 1, 4.5)
    store.rate(pid, 2, 3)
    store.rate(pid, 1, 5)                                          # mise à jour d'une note
    assert store.ratings(pid) == {1: 5.0, 2: 3.0}
    store.unrate(pid, 2)
    assert store.ratings(ProfileStore(store.path).list_profiles()[0][0]) == {1: 5.0}   # relu depuis le disque


@pytest.mark.parametrize("bad", [0, 0.25, 5.5, -1, 4.3])
def test_rate_rejects_invalid_values(store, bad):
    pid = store.create("Hiba")
    with pytest.raises(ValueError):
        store.rate(pid, 1, bad)


def test_fav_genres_are_sorted_and_unique(store):
    pid = store.create("Hiba")
    store.set_fav_genres(pid, ["Drama", "Action", "Drama"])
    assert store.get(pid)["fav_genres"] == ["Action", "Drama"]


def test_delete_and_unknown_profile(store):
    pid = store.create("Hiba")
    store.delete(pid)
    assert not store.exists(pid)
    with pytest.raises(KeyError):
        store.get(pid)


def test_corrupted_file_does_not_crash(store):
    store.path.parent.mkdir(parents=True, exist_ok=True)
    store.path.write_text("{ceci n'est pas du json", encoding="utf-8")
    assert store.list_profiles() == []
    store.create("Hiba")                                            # on peut repartir sur un fichier sain
    assert json.loads(store.path.read_text(encoding="utf-8"))["profiles"]


def test_no_temp_file_left_behind(store):
    store.create("Hiba")
    assert [p.name for p in store.path.parent.iterdir()] == ["profiles.json"]


def test_summary_and_thresholds():
    assert summary({}) == (0, None, 0)
    n, mean, liked = summary({1: 5.0, 2: 3.0, 3: 4.0})
    assert n == 3 and mean == pytest.approx(4.0) and liked == 2
    assert min_films_for(5) == 2 and min_films_for(20) == 3


def test_profile_from_store_matches_ontology_definition(store):
    """Un profil saisi dans l'application donne le même résultat que le calcul de l'ontologie."""
    onto = ROOT / "ontology" / "movierec_light.owl"
    if not onto.exists():
        pytest.skip("ontologie absente")
    from ml.knowledge import KnowledgeBase
    kb = KnowledgeBase.from_ontology(onto)
    pid = store.create("Test")
    action = [int(i) for i in np.flatnonzero(kb.genre_matrix[:, kb.genre_index["Action"]] > 0)[:6]]
    for k, idx in enumerate(action):
        store.rate(pid, int(kb.movie_ids[idx]), 5 if k < 4 else 2)
    ratings = store.ratings(pid)
    idx = [int(np.flatnonzero(kb.movie_ids == mid)[0]) for mid in ratings]
    prof = kb.profile_from_ratings(idx, list(ratings.values()), min_films=2)
    g = kb.genre_index["Action"]
    assert np.isfinite(prof.score[g]) and prof.score[g] > 0
    assert prof.mu[g].sum() == pytest.approx(1.0)                  # partition floue : somme des degrés = 1

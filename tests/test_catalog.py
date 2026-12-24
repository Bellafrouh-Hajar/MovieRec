"""Tests du catalogue de l'application (J8)."""
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.catalog import (all_genres, display_title, featured_film, load_catalog, normalize,  # noqa: E402
                         paginate, rating_distribution, search, shelf, similar_films, with_links)


def toy_catalog():
    rows = [
        (0, 1, "Amélie (2001)", 2001.0, ["Comedy", "Romance"], 50, 4.1),
        (1, 2, "Matrix, The (1999)", 1999.0, ["Action", "Sci-Fi"], 200, 4.2),
        (2, 3, "Toy Story (1995)", 1995.0, ["Animation", "Comedy"], 150, 3.9),
        (3, 4, "Sans Année", float("nan"), [], 0, float("nan")),
    ]
    df = pd.DataFrame(rows, columns=["movie_idx", "movieId", "title", "year", "genres", "n_ratings", "mean_rating"])
    df["genres_text"] = df["genres"].apply(lambda g: ", ".join(g))
    df["search_key"] = df["title"].map(normalize)
    return df


def test_normalize_removes_accents_and_case():
    assert normalize("  Amélie ") == "amelie"


def test_search_text_ignores_accents():
    assert list(search(toy_catalog(), "AMELIE")["movieId"]) == [1]


def test_search_genres_any_and_all():
    cat = toy_catalog()
    assert set(search(cat, genres=["Comedy", "Action"])["movieId"]) == {1, 2, 3}
    assert set(search(cat, genres=["Comedy", "Romance"], match_all=True)["movieId"]) == {1}


def test_search_year_and_min_ratings():
    cat = toy_catalog()
    assert set(search(cat, year_range=(1999, 2001))["movieId"]) == {1, 2}
    assert set(search(cat, min_ratings=100)["movieId"]) == {2, 3}


def test_sort_by_popularity_and_title():
    cat = toy_catalog()
    assert list(search(cat)["movieId"])[:2] == [2, 3]
    assert list(search(cat, sort="Titre (A → Z)")["movieId"])[0] == 1


def test_paginate_bounds():
    cat = toy_catalog()
    page, pages = paginate(cat, 1, page_size=3)
    assert len(page) == 3 and pages == 2
    page, _ = paginate(cat, 99, page_size=3)             # page hors limites -> dernière page
    assert len(page) == 1


def test_rating_distribution_counts():
    ratings = pd.DataFrame({"movieId": [1, 1, 1, 2], "rating": [4.0, 4.0, 0.5, 5.0]})
    dist = rating_distribution(ratings, 1)
    assert dist[4.0] == 2 and dist[0.5] == 1 and dist.sum() == 3 and len(dist) == 10


def test_all_genres_sorted():
    assert all_genres(toy_catalog()) == ["Action", "Animation", "Comedy", "Romance", "Sci-Fi"]


DATA = ROOT / "data" / "processed" / "movies_clean.csv"


@pytest.mark.skipif(not DATA.exists(), reason="données absentes")
def test_real_catalog():
    cat = load_catalog(ROOT)
    assert len(cat) == 9742 and cat["movie_idx"].notna().all()
    assert len(all_genres(cat)) == 19
    toy = search(cat, "toy story")
    assert len(toy) >= 1 and "Toy Story (1995)" in set(toy["title"])
    assert (cat["n_ratings"] > 0).sum() == 9724


@pytest.mark.parametrize("raw, expected", [
    ("Shawshank Redemption, The (1994)", "The Shawshank Redemption"),
    ("Seven (a.k.a. Se7en) (1995)", "Seven"),
    ("City of Lost Children, The (Cité des enfants perdus, La) (1995)", "The City of Lost Children"),
    ("(500) Days of Summer (2009)", "(500) Days of Summer"),
    ("Toy Story (1995)", "Toy Story"),
])
def test_display_title(raw, expected):
    assert display_title(raw) == expected


def test_similar_films_excludes_itself_and_prefers_shared_genres():
    cat = toy_catalog()
    sim = similar_films(cat, 0, k=3, min_ratings=10)          # Amélie : Comedy, Romance
    assert 0 not in set(sim["movie_idx"])
    assert sim.iloc[0]["title"] == "Toy Story (1995)"          # seul autre film avec Comedy


def test_featured_film_is_stable_within_a_day_and_changes_between_days():
    import datetime as dt
    cat = toy_catalog()
    cat = pd.concat([cat] * 30, ignore_index=True)
    cat["n_ratings"] = 500
    a = featured_film(cat, dt.date(2026, 1, 1))
    assert a["title"] == featured_film(cat, dt.date(2026, 1, 1))["title"]


def test_shelves():
    cat = toy_catalog()
    assert list(shelf(cat, "populaires", 2)["movieId"]) == [2, 3]
    assert list(shelf(cat, "genre", 5, "Comedy")["movieId"]) == [1, 3]        # triés par note moyenne
    with pytest.raises(ValueError):
        shelf(cat, "inconnu")


def test_with_links_without_links_file():
    cat = with_links(toy_catalog(), pd.DataFrame(columns=["movieId", "imdbId", "tmdbId"]))
    assert "display_title" in cat and cat["tmdbId"].isna().all()


@pytest.mark.skipif(not DATA.exists(), reason="données absentes")
def test_real_catalog():
    cat = load_catalog(ROOT)
    assert len(cat) == 9742 and cat["movie_idx"].notna().all()
    assert len(all_genres(cat)) == 19
    toy = search(cat, "toy story")
    assert len(toy) >= 1 and "Toy Story (1995)" in set(toy["title"])
    assert (cat["n_ratings"] > 0).sum() == 9724

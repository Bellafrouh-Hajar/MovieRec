"""Tests d'intégrité des données prétraitées (produites par notebooks/01_preprocessing.ipynb).

Lancement depuis la racine du projet :  pytest
Les tests sont ignorés (skip) si data/processed/ ne contient pas encore les fichiers.
"""
from pathlib import Path

import pandas as pd
import pytest

PROCESSED_DIR = Path(__file__).resolve().parents[1] / "data" / "processed"

EXPECTED_COLUMNS = {
    "movies_clean": ["movieId", "title", "genres", "n_genres"],
    "ratings_clean": ["userId", "movieId", "rating", "timestamp"],
    "tags_clean": ["userId", "movieId", "tag", "timestamp"],
    "interactions": ["userId", "movieId", "rating"],
    "movies_genres": ["movieId", "genre"],
}


@pytest.fixture(scope="module")
def tables():
    loaded = {}
    for name in EXPECTED_COLUMNS:
        path = PROCESSED_DIR / f"{name}.csv"
        if not path.is_file():
            pytest.skip(f"{path.name} absent : exécutez notebooks/01_preprocessing.ipynb")
        loaded[name] = pd.read_csv(path)
    return loaded


def test_expected_columns(tables):
    for name, columns in EXPECTED_COLUMNS.items():
        assert list(tables[name].columns) == columns, f"Colonnes inattendues dans {name}"


def test_no_missing_values(tables):
    for name, table in tables.items():
        assert table.isna().sum().sum() == 0, f"Valeurs manquantes dans {name}"


def test_no_duplicate_rows(tables):
    for name, table in tables.items():
        assert not table.duplicated().any(), f"Lignes dupliquées dans {name}"


def test_rating_scale(tables):
    for name in ("ratings_clean", "interactions"):
        ratings = tables[name]["rating"]
        assert ratings.between(0.5, 5.0).all(), f"Notes hors de [0.5, 5] dans {name}"
        assert ((ratings * 2) % 1 == 0).all(), f"Notes qui ne sont pas des multiples de 0.5 dans {name}"


def test_unique_keys(tables):
    assert tables["movies_clean"]["movieId"].is_unique
    assert not tables["interactions"].duplicated(["userId", "movieId"]).any()
    assert not tables["ratings_clean"].duplicated(["userId", "movieId"]).any()


def test_referential_integrity(tables):
    known_movies = set(tables["movies_clean"]["movieId"])
    for name in ("ratings_clean", "tags_clean", "interactions", "movies_genres"):
        assert set(tables[name]["movieId"]) <= known_movies, f"movieId inconnus dans {name}"


def test_interactions_match_ratings(tables):
    columns = ["userId", "movieId", "rating"]
    left = tables["interactions"].sort_values(columns[:2]).reset_index(drop=True)
    right = tables["ratings_clean"][columns].sort_values(columns[:2]).reset_index(drop=True)
    pd.testing.assert_frame_equal(left, right)


def test_genres_consistency(tables):
    movies, links = tables["movies_clean"], tables["movies_genres"]
    assert movies["n_genres"].sum() == len(links)
    counts = links.groupby("movieId").size()
    expected = movies.set_index("movieId")["n_genres"]
    expected = expected[expected > 0]
    assert counts.sort_index().equals(expected.sort_index().astype(counts.dtype))
    assert "(no genres listed)" not in set(links["genre"])

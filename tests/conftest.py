"""
Monde fictif pour les tests (J13) : un mini-MovieLens créé de toutes pièces dans un dossier temporaire.

Il ne dépend d'AUCUN fichier du dossier data/ : les tests qui l'utilisent tournent donc aussi sur GitHub Actions.
Contenu : 100 utilisateurs, 80 films, 6 genres, environ 4 000 notes. Chaque utilisateur a un genre préféré
(il le note mieux), ce qui donne des profils de goûts réalistes. Tout est fixé par une graine (reproductible).
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

GENRES = ["Action", "Comedy", "Drama", "Horror", "Romance", "Sci-Fi"]
N_USERS, N_MOVIES, PER_USER = 100, 80, 40


def _write_files(root):
    rng = np.random.default_rng(7)
    folder = Path(root) / "data" / "processed"
    folder.mkdir(parents=True)
    genres_of = []
    for m in range(N_MOVIES):
        k = 1 + (m % 3)                                       # 1 à 3 genres par film
        genres_of.append(sorted(rng.choice(len(GENRES), size=k, replace=False).tolist()))
    genres_of[0] = []                                         # un film sans genre (cas limite)
    movies = pd.DataFrame({
        "movieId": np.arange(100, 100 + N_MOVIES),
        "title": [f"Film numéro {m} ({1950 + m})" for m in range(N_MOVIES)],
        "genres": ["|".join(GENRES[g] for g in gs) if gs else "(no genres listed)" for gs in genres_of],
    })
    movies["n_genres"] = [len(g) for g in genres_of]
    movies.to_csv(folder / "movies_clean.csv", index=False)
    pd.DataFrame({"movieId": movies["movieId"], "movie_idx": np.arange(N_MOVIES),
                  "year": 1950 + np.arange(N_MOVIES), "year_missing": 0}).to_csv(folder / "movie_features.csv", index=False)

    rows = []
    for u in range(N_USERS):
        favorite = u % len(GENRES)
        for m in rng.choice(N_MOVIES, size=PER_USER, replace=False):
            like = favorite in genres_of[m]
            rating = float(np.clip(rng.normal(4.3 if like else 2.8, 0.7), 0.5, 5.0).round(0))
            rows.append((u + 1, 100 + int(m), rating, 1_000_000 + len(rows)))
    pd.DataFrame(rows, columns=["userId", "movieId", "rating", "timestamp"]).to_csv(folder / "ratings_clean.csv", index=False)
    return genres_of


@pytest.fixture(scope="session")
def mini_world(tmp_path_factory):
    """(racine, catalogue, notes, base de connaissances, moteur de démarrage à froid, explicateur)."""
    from app.catalog import load_catalog, load_ratings
    from app.explanations import AppExplainer
    from app.recommend import ColdStartRecommender
    from ml.knowledge import KnowledgeBase

    root = tmp_path_factory.mktemp("monde")
    genres_of = _write_files(root)
    ratings = load_ratings(root)
    catalog = load_catalog(root, ratings)

    gm = np.zeros((N_MOVIES, len(GENRES)))
    for m, gs in enumerate(genres_of):
        gm[m, gs] = 1
    shape = (N_USERS, len(GENRES))
    arrays = [np.full(shape, np.nan) for _ in range(4)] + [np.full(shape + (3,), np.nan)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)            # moyenne d'un tableau encore vide
        kb = KnowledgeBase(GENRES, gm, catalog["title"].tolist(), catalog["year"].tolist(), catalog["movieId"].tolist(),
                           list(range(1, N_USERS + 1)), *arrays, t1=0.11, t2=0.25)
    id2idx = dict(zip(catalog["movieId"], catalog["movie_idx"]))
    for u, grp in ratings.groupby("userId"):
        p = kb.profile_from_ratings(grp["movieId"].map(id2idx).to_numpy(), grp["rating"].to_numpy())
        i = int(u) - 1
        kb.pref_score[i], kb.pref_n[i], kb.pref_share[i], kb.pref_avg[i], kb.pref_mu[i] = p.score, p.n, p.share, p.avg, p.mu
    cold = ColdStartRecommender(kb, catalog, ratings)
    return root, catalog, ratings, kb, cold, AppExplainer(kb, catalog, cold)

"""
MovieRec - Moteur de recommandation de l'application (J10). Aucune dépendance à Streamlit.

Deux situations :
  * utilisateur de MovieLens (déjà connu du réseau de neurones) : score HYBRIDE du J7
        α · réseau NCF + (1 - α) · ontologie, avec les scores du réseau pré-calculés ;
  * nouvel utilisateur (démarrage à froid) : le réseau ne le connaît pas, on combine
        - une similarité entre films calculée sur les notes de MovieLens (« ceux qui ont aimé ... aiment aussi ... »),
        - le profil flou de genres (score sémantique de l'ontologie),
        - la qualité du film (note moyenne corrigée par le nombre de notes),
        - un petit bonus pour les genres cochés au questionnaire.
Dans les deux cas, les films déjà notés par la personne ne sont jamais proposés.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from ml.hybrid import HybridRecommender, semantic_scores

LIKE = 4.0
MIN_RATINGS = 20                 # un film doit avoir au moins ce nombre de notes pour être proposé
QUALITY_PRIOR = 50               # poids de la moyenne globale dans la note corrigée
COLD_WEIGHTS = {"cf": 1.0, "sem": 0.25, "qual": 0.5, "fav": 0.3}   # choisis sur la simulation ml/eval_cold_start.py
POP_POWER = 0.1                 # léger frein aux films très populaires (compromis précision / diversité, voir ml/eval_cold_start.py)
DL_FILE = "dl_scores.npy"


def zscore(x, mask=None):
    """Centre et réduit les valeurs (sur les films éligibles seulement si `mask` est donné)."""
    x = np.asarray(x, dtype=float)
    ref = x if mask is None else x[mask]
    return (x - ref.mean()) / (ref.std() + 1e-9)


def dl_path(root):
    return Path(root) / "data" / "processed" / DL_FILE


# ---------------------------------------------------------------- nouveaux profils
class ColdStartRecommender:
    def __init__(self, kb, catalog, ratings, weights=None, min_ratings=MIN_RATINGS, pop_power=POP_POWER):
        """
        kb : KnowledgeBase ; catalog : colonnes movie_idx, movieId, n_ratings, mean_rating, genres ;
        ratings : colonnes userId, movieId, rating (jeu MovieLens).
        """
        self.kb, self.weights = kb, dict(COLD_WEIGHTS, **(weights or {}))
        self.pop_power = pop_power        # > 0 : freine les films très populaires dans la similarité
        cat = catalog.sort_values("movie_idx").reset_index(drop=True)
        self.n_movies = int(cat["movie_idx"].max()) + 1
        self.catalog = cat
        n = np.zeros(self.n_movies)
        mean = np.full(self.n_movies, np.nan)
        n[cat["movie_idx"]] = cat["n_ratings"].to_numpy()
        mean[cat["movie_idx"]] = cat["mean_rating"].to_numpy()
        self.n, self.eligible_base = n, n >= min_ratings
        glob = np.nansum(n * np.nan_to_num(mean)) / n.sum()
        self.quality = np.where(n > 0, (n * np.nan_to_num(mean) + QUALITY_PRIOR * glob) / (n + QUALITY_PRIOR), glob)

        movie_idx = ratings["movieId"].map(cat.set_index("movieId")["movie_idx"])
        users = ratings["userId"].astype("category").cat.codes
        keep = (ratings["rating"] >= LIKE) & movie_idx.notna()
        X = sparse.csr_matrix((np.ones(keep.sum()), (movie_idx[keep].astype(int), users[keep])),
                              shape=(self.n_movies, int(users.max()) + 1))
        norms = np.sqrt(np.asarray(X.multiply(X).sum(axis=1)).ravel())
        self.X = sparse.diags(1.0 / np.maximum(norms, 1e-9)) @ X          # lignes normalisées : produit = cosinus
        self._setup = {"cand": np.arange(self.n_movies)}

    def components(self, movie_idx, ratings, fav_genres=()):
        """Les quatre scores bruts (un par film) pour un profil donné."""
        movie_idx = np.asarray(movie_idx, dtype=int)
        ratings = np.asarray(ratings, dtype=float)
        if len(movie_idx):
            w = ratings - 3.0                                              # note 5 : +2, note 1 : -2
            cf = (sparse.csr_matrix(w[None, :]) @ (self.X[movie_idx] @ self.X.T)).toarray().ravel()
            cf = cf / np.maximum(self.n, 1.0) ** self.pop_power
            prefs = self.kb.profile_from_ratings(movie_idx, ratings, min_films=2 if len(movie_idx) < 20 else 3)
            sem = semantic_scores(self.kb, self._setup, "appreciation", prefs=[prefs])[0]
        else:
            cf, sem = np.zeros(self.n_movies), np.zeros(self.n_movies)
        fav = np.zeros(self.n_movies)
        favs = [self.kb.genre_index[g] for g in fav_genres if g in self.kb.genre_index]
        if favs:
            G = self.kb.genre_matrix
            fav = G[:, favs].sum(axis=1) / np.maximum(1.0, G.sum(axis=1))
        return {"cf": cf, "sem": sem, "qual": self.quality, "fav": fav}

    def score(self, movie_idx, ratings, fav_genres=()):
        """Score final (NaN pour les films non proposables : trop peu de notes ou déjà notés)."""
        ok = self.eligible_base.copy()
        ok[np.asarray(movie_idx, dtype=int)] = False
        comp = self.components(movie_idx, ratings, fav_genres)
        total = np.zeros(self.n_movies)
        for name, values in comp.items():
            if self.weights.get(name, 0) and (name != "cf" or len(movie_idx)):
                total += self.weights[name] * zscore(values, ok)
        return np.where(ok, total, np.nan)


# ---------------------------------------------------------------- utilisateurs MovieLens
class MovieLensRecommender:
    """Score hybride du J7 à partir des scores du réseau pré-calculés (fichier dl_scores.npy)."""

    def __init__(self, kb, dl_scores, cand, alpha=0.9, variant="appreciation", mode="zscore"):
        setup = {"cand": np.asarray(cand)}
        self.cand = setup["cand"]
        pop = np.ones(len(self.cand))
        setup["pop"] = pop
        self.hybrid = HybridRecommender(kb, setup, dl_scores, variant, alpha, mode)
        self._scores = None

    def score(self, user_idx):
        if self._scores is None:
            self._scores = self.hybrid.scores()
        return self._scores[user_idx]

    def ranking(self, user_idx, exclude_movie_idx):
        """Score sur tous les films (NaN si non candidat ou déjà noté)."""
        out = np.full(self.hybrid.kb.n_movies, np.nan)
        out[self.cand] = self.score(user_idx)
        out[np.asarray(list(exclude_movie_idx), dtype=int)] = np.nan
        return out


# ---------------------------------------------------------------- sélection du top-k
def top_k(score, catalog, k=10, genre=None):
    """Tableau des k meilleurs films (colonnes du catalogue + `score`), éventuellement dans un genre."""
    cat = catalog.set_index("movie_idx", drop=False)
    idx = np.flatnonzero(~np.isnan(score))
    if genre:
        idx = np.array([i for i in idx if i in cat.index and genre in cat.at[i, "genres"]], dtype=int)
    idx = idx[np.argsort(-score[idx], kind="stable")][:k]
    out = cat.loc[idx].copy()
    out["score"] = score[idx]
    return out.reset_index(drop=True)

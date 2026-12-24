"""
MovieRec - Base de connaissances lue depuis l'ontologie (films, genres, préférences floues).

L'ontologie (`ontology/movierec.owl`) est la source de vérité : ce module la charge une
fois avec Owlready2 et la convertit en tableaux NumPy indexés comme le réseau de neurones
(`indiceFilm`, `indiceUtilisateur`). Le score hybride et les explications travaillent
ensuite sur ces tableaux, ce qui est rapide.

Il sait aussi calculer le profil d'un nouvel utilisateur à partir de ses notes
(`profile_from_ratings`), avec exactement la même définition que
`ontology/build_user_genre_profile.py`.
"""
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_ONTOLOGY_DIR = Path(__file__).resolve().parents[1] / "ontology"
if str(_ONTOLOGY_DIR) not in sys.path:
    sys.path.insert(0, str(_ONTOLOGY_DIR))
from fuzzy_sets import CROSSOVER_RATIO, LEVELS, load_config, memberships  # noqa: E402

LIKE_THRESHOLD = 4.0


@dataclass
class UserPrefs:
    """Préférences d'un utilisateur : un vecteur par genre (NaN = pas de préférence connue)."""
    score: np.ndarray    # (G,) part des films aimés qui sont du genre
    n: np.ndarray        # (G,) nombre de films notés dans le genre
    share: np.ndarray    # (G,) part des films notés qui sont du genre
    avg: np.ndarray      # (G,) note moyenne dans le genre
    mu: np.ndarray       # (G, 3) degrés d'appartenance (faible, moyen, élevé)

    def known(self):
        return ~np.isnan(self.score)


class KnowledgeBase:
    def __init__(self, genres, genre_matrix, titles, years, movie_ids, user_ids,
                 pref_score, pref_n, pref_share, pref_avg, pref_mu,
                 t1, t2, min_films=3, ratio=CROSSOVER_RATIO):
        self.genres = list(genres)
        self.genre_index = {g: i for i, g in enumerate(self.genres)}
        self.genre_matrix = np.asarray(genre_matrix, dtype=np.float32)   # (n_movies, G)
        self.titles = list(titles)
        self.years = np.asarray(years, dtype=float)
        self.movie_ids = np.asarray(movie_ids)
        self.user_ids = np.asarray(user_ids)
        self.pref_score, self.pref_n = pref_score, pref_n
        self.pref_share, self.pref_avg, self.pref_mu = pref_share, pref_avg, pref_mu
        self.t1, self.t2, self.min_films, self.ratio = float(t1), float(t2), int(min_films), float(ratio)
        with np.errstate(all="ignore"):
            mean = np.nanmean(pref_score, axis=0) if pref_score.size else np.ones(len(self.genres))
        self.genre_mean_score = np.where(np.isfinite(mean) & (mean > 0), mean, 1.0)

    @property
    def n_movies(self):
        return self.genre_matrix.shape[0]

    @property
    def n_users(self):
        return self.pref_score.shape[0]

    @property
    def n_genres(self):
        return len(self.genres)

    # ------------------------------------------------------------- accès
    def film_genres(self, movie_idx):
        return [self.genres[g] for g in np.flatnonzero(self.genre_matrix[movie_idx] > 0)]

    def title(self, movie_idx):
        return self.titles[movie_idx]

    def user_prefs(self, user_idx):
        return UserPrefs(self.pref_score[user_idx], self.pref_n[user_idx], self.pref_share[user_idx],
                         self.pref_avg[user_idx], self.pref_mu[user_idx])

    def profile_from_ratings(self, movie_idx, ratings, like_threshold=LIKE_THRESHOLD, min_films=None):
        """
        Profil d'un utilisateur calculé à partir de ses notes (nouvel utilisateur de l'application).
        Même définition que build_user_genre_profile.py : score = part des films aimés
        (note >= seuil) qui sont du genre ; préférence conservée si le genre compte au moins
        `min_films` films notés et un score > 0.
        """
        min_films = self.min_films if min_films is None else min_films
        rated = np.asarray(movie_idx, dtype=int)
        r = np.asarray(ratings, dtype=float)
        G = self.n_genres
        out = UserPrefs(*(np.full(G, np.nan) for _ in range(4)), np.full((G, 3), np.nan))
        if len(rated) == 0:
            return out
        M = self.genre_matrix[rated] > 0                       # (R, G)
        liked = r >= like_threshold
        n_rated = M.sum(axis=0)
        n_liked = (M & liked[:, None]).sum(axis=0)
        n_liked_total = liked.sum()
        for g in range(G):
            if n_rated[g] < min_films or n_liked_total == 0 or n_liked[g] == 0:
                continue
            score = n_liked[g] / n_liked_total
            out.score[g] = score
            out.n[g] = n_rated[g]
            out.share[g] = n_rated[g] / len(rated)
            out.avg[g] = r[M[:, g]].mean()
            mu = memberships(score, self.t1, self.t2, self.ratio)
            out.mu[g] = [mu[level] for level in LEVELS]
        return out

    # --------------------------------------------------------- chargement
    @classmethod
    def from_ontology(cls, owl_path, config_path=None):
        """Charge `movierec.owl` (ou l'extrait léger) avec Owlready2."""
        from owlready2 import World
        owl_path = Path(owl_path)
        config = load_config(config_path or owl_path.parent / "fuzzy_config.json")
        world = World()
        onto = world.get_ontology(owl_path.resolve().as_posix()).load()
        try:
            genres = sorted(str(g.nomGenre) for g in onto.Genre.instances() if g.nomGenre)
            gi = {g: i for i, g in enumerate(genres)}

            films = [f for f in onto.Film.instances() if f.indiceFilm is not None]
            users = [u for u in onto.Utilisateur.instances() if u.indiceUtilisateur is not None]
            n_movies = max(int(f.indiceFilm) for f in films) + 1
            n_users = max(int(u.indiceUtilisateur) for u in users) + 1

            genre_matrix = np.zeros((n_movies, len(genres)), dtype=np.float32)
            titles = [None] * n_movies
            years = np.full(n_movies, np.nan)
            movie_ids = np.full(n_movies, -1, dtype=int)
            for f in films:
                i = int(f.indiceFilm)
                titles[i] = str(f.titre) if f.titre else None
                movie_ids[i] = int(f.identifiantFilm)
                if f.anneeSortie is not None:
                    years[i] = int(f.anneeSortie)
                for g in f.aPourGenre:
                    genre_matrix[i, gi[str(g.nomGenre)]] = 1.0

            user_ids = np.full(n_users, -1, dtype=int)
            for u in users:
                user_ids[int(u.indiceUtilisateur)] = int(u.identifiantUtilisateur)

            shape = (n_users, len(genres))
            score, n, share, avg = (np.full(shape, np.nan) for _ in range(4))
            mu = np.full(shape + (3,), np.nan)
            for p in onto.PreferenceGenre.instances():
                u, g = int(p.pourUtilisateur.indiceUtilisateur), gi[str(p.pourGenre.nomGenre)]
                score[u, g] = float(p.score)
                n[u, g] = int(p.nombreFilmsNotes) if p.nombreFilmsNotes is not None else np.nan
                share[u, g] = float(p.partFilmsNotes) if p.partFilmsNotes is not None else np.nan
                avg[u, g] = float(p.noteMoyenneGenre) if p.noteMoyenneGenre is not None else np.nan
                mu[u, g] = [float(p.muFaible), float(p.muMoyen), float(p.muEleve)]
        finally:
            world.close()
        return cls(genres, genre_matrix, titles, years, movie_ids, user_ids,
                   score, n, share, avg, mu, config["t1"], config["t2"], config["min_films"],
                   config.get("crossover_ratio", CROSSOVER_RATIO))

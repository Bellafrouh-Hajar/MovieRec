"""
MovieRec - Générateur d'explications par règles floues.

Chaque règle donne un degré de vérité entre 0 et 1 (logique floue : ET = min, OU = max).
Une règle dont le degré atteint le seuil (0,5) devient une raison affichée ; on garde
au plus 3 raisons, les plus fortes d'abord.

Règles :
  genre_favori      : le film a un genre que l'utilisateur aime BEAUCOUP  (μ_élevé)
  genre_modere      : le film a un genre que l'utilisateur aime MOYENNEMENT (μ_moyen)
  films_similaires  : l'utilisateur a aimé des films aux genres très proches
  decouverte        : le film sort de ses habitudes mais le réseau le juge très bon
  modele_dl         : le réseau de neurones le place tout en haut pour cet utilisateur
  populaire         : film très noté et bien noté par l'ensemble des utilisateurs
"""
from dataclasses import dataclass, field

import numpy as np

THRESHOLD = 0.5
MAX_REASONS = 3
SIMILARITY = 0.5                  # Jaccard minimal entre genres de deux films
LIKE_THRESHOLD = 4.0
PRIORITY = ("genre_favori", "films_similaires", "genre_modere", "decouverte", "modele_dl", "populaire")


def ramp(x, low, high):
    """Fonction d'appartenance croissante : 0 en dessous de `low`, 1 au-dessus de `high`."""
    if high <= low:
        return float(x >= high)
    return float(np.clip((x - low) / (high - low), 0.0, 1.0))


def fuzzy_and(*values):
    return float(min(values))


def fuzzy_or(*values):
    return float(max(values))


@dataclass
class Explanation:
    text: str
    rules: list = field(default_factory=list)        # [(nom_règle, degré, détail)]
    criteria: dict = field(default_factory=dict)     # degré de chaque règle (toutes)

    def __str__(self):
        return self.text


class Explainer:
    def __init__(self, kb, film_n=None, film_mean=None):
        """film_n / film_mean : nombre de notes et note moyenne par movie_idx (facultatifs)."""
        self.kb = kb
        self.film_n, self.film_mean = film_n, film_mean

    # ------------------------------------------------------------ règles
    def _genre_rule(self, prefs, genres, level):
        best, best_g = 0.0, None
        for g in genres:
            mu = prefs.mu[self.kb.genre_index[g], level]
            if np.isfinite(mu) and mu > best:
                best, best_g = float(mu), g
        return best, best_g

    def _similar(self, movie_idx, liked):
        if liked is None or len(liked) == 0:
            return 0.0, []
        G = self.kb.genre_matrix > 0
        film = G[movie_idx]
        liked = np.asarray([m for m in liked if m != movie_idx], dtype=int)
        if len(liked) == 0:
            return 0.0, []
        inter = (G[liked] & film).sum(1)
        union = (G[liked] | film).sum(1)
        jac = np.where(union > 0, inter / np.maximum(union, 1), 0.0)
        keep = np.flatnonzero(jac >= SIMILARITY)
        order = keep[np.argsort(-jac[keep], kind="stable")]
        return ramp(len(keep), 0, 2), [int(liked[i]) for i in order]

    def _popular(self, movie_idx):
        if self.film_n is None or self.film_mean is None:
            return 0.0
        return fuzzy_and(ramp(self.film_n[movie_idx], 50, 200), ramp(self.film_mean[movie_idx], 3.5, 4.0))

    def evaluate_rules(self, prefs, movie_idx, dl_percentile, liked=None):
        genres = self.kb.film_genres(movie_idx)
        fav, fav_g = self._genre_rule(prefs, genres, 2)
        mod, mod_g = self._genre_rule(prefs, [g for g in genres if g != fav_g], 1)
        sim, sim_films = self._similar(movie_idx, liked)
        dl_high = ramp(dl_percentile, 0.85, 0.97)
        habit = fuzzy_or(fav, mod)
        degrees = {
            "genre_favori": fav, "genre_modere": mod, "films_similaires": sim,
            "decouverte": fuzzy_and(1.0 - habit, dl_high),
            "modele_dl": dl_high, "populaire": self._popular(movie_idx),
        }
        detail = {"genre_favori": fav_g, "genre_modere": mod_g, "films_similaires": sim_films}
        return degrees, detail

    # --------------------------------------------------------- explication
    def explain(self, prefs, movie_idx, dl_percentile, liked=None):
        degrees, detail = self.evaluate_rules(prefs, movie_idx, dl_percentile, liked)
        active = [(n, degrees[n]) for n in PRIORITY if degrees[n] >= THRESHOLD]
        active.sort(key=lambda r: -r[1])                      # tri stable : priorité à égalité
        active = active[:MAX_REASONS]
        reasons = [self._sentence(n, detail.get(n), movie_idx) for n, _ in active]
        if reasons:
            text = "Recommandé car : " + " ; ".join(reasons) + "."
        else:
            text = "Recommandé surtout par le réseau de neurones (pas de raison simple à donner)."
        return Explanation(text, [(n, round(d, 3), detail.get(n)) for n, d in active],
                           {n: round(d, 3) for n, d in degrees.items()})

    def _sentence(self, rule, info, movie_idx):
        if rule == "genre_favori":
            return f"vous appréciez beaucoup le genre {info}"
        if rule == "genre_modere":
            return f"vous appréciez assez le genre {info}"
        if rule == "films_similaires":
            title = self.kb.title(info[0]) if info else "d'autres films"
            return f"vous avez aimé des films proches, par exemple « {title} »"
        if rule == "decouverte":
            return "c'est une découverte hors de vos habitudes, que le modèle juge très pertinente"
        if rule == "modele_dl":
            return "le modèle de recommandation le classe parmi les meilleurs pour vous"
        return "c'est un film populaire et bien noté"


def liked_by_user(train, threshold=LIKE_THRESHOLD):
    """Dictionnaire user_idx -> liste de movie_idx aimés (note >= seuil)."""
    liked = train[train["rating"] >= threshold]
    return liked.groupby("user_idx")["movie_idx"].apply(list).to_dict()


def film_statistics(train, n_movies):
    """Nombre de notes et note moyenne de chaque film (vecteurs indexés par movie_idx)."""
    g = train.groupby("movie_idx")["rating"].agg(["size", "mean"])
    n = np.zeros(n_movies); mean = np.zeros(n_movies)
    n[g.index] = g["size"].to_numpy(); mean[g.index] = g["mean"].to_numpy()
    return n, mean

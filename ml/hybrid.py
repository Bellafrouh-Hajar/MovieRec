"""
MovieRec - Score hybride : α · (réseau de neurones) + (1 - α) · (score sémantique).

Le score sémantique vient de l'ontologie : pour un film, on regarde ses genres et on
mesure à quel point l'utilisateur les aime (degrés flous faible / moyen / élevé).
Les deux scores n'ont pas la même échelle ; on les ramène à une échelle commune
(score centré-réduit par utilisateur, ou rang percentile) avant de les mélanger.

    α = 1  -> réseau de neurones seul
    α = 0  -> ontologie seule
"""
import numpy as np

from ml.evaluation import to_rank

VARIANTS = ("degre", "relative", "appreciation")
LEVEL_WEIGHTS = np.array([0.0, 0.5, 1.0])   # faible, moyen, élevé
RELATIVE_CAP = 3.0
SHRINK = 5.0
POP_TIEBREAK = 1e-6


def genre_affinity(kb, variant="degre", prefs=None):
    """
    Matrice d'affinité (utilisateurs, genres). `prefs` : liste de UserPrefs pour des
    utilisateurs hors ontologie (nouveaux utilisateurs) ; sinon on lit la base.
    """
    if variant not in VARIANTS:
        raise ValueError(f"variante inconnue : {variant} (attendu : {VARIANTS})")
    if prefs is None:
        mu, score, n, avg = kb.pref_mu, kb.pref_score, kb.pref_n, kb.pref_avg
    else:
        mu = np.stack([p.mu for p in prefs]); score = np.stack([p.score for p in prefs])
        n = np.stack([p.n for p in prefs]); avg = np.stack([p.avg for p in prefs])

    if variant == "degre":
        out = np.nansum(mu * LEVEL_WEIGHTS, axis=2)
    elif variant == "relative":
        out = np.nan_to_num(np.minimum(score / kb.genre_mean_score, RELATIVE_CAP), nan=0.0)
    else:  # appréciation : note moyenne du genre moins note moyenne de l'utilisateur
        w = np.nan_to_num(n)
        user_mean = (np.nan_to_num(avg) * w).sum(1, keepdims=True) / np.maximum(w.sum(1, keepdims=True), 1)
        shrink = w / (w + SHRINK)
        out = np.where(np.isnan(avg), 0.0, (avg - user_mean) * shrink)
    return np.nan_to_num(out)


def semantic_scores(kb, setup, variant="degre", prefs=None):
    """Score sémantique (utilisateurs, candidats) = moyenne de l'affinité sur les genres du film."""
    A = genre_affinity(kb, variant, prefs)                       # (U, G)
    G = kb.genre_matrix[setup["cand"]]                           # (C, G)
    return A @ G.T / np.maximum(1.0, G.sum(axis=1))[None, :]


def zscore(x):
    """Centre et réduit chaque ligne (utilisateur) : garde l'écart entre les films, contrairement au rang."""
    return (x - x.mean(axis=1, keepdims=True)) / (x.std(axis=1, keepdims=True) + 1e-9)


def blend(alpha, dl, sem, pop=None, mode="zscore"):
    """
    α · DL + (1 - α) · sémantique, après mise à la même échelle.
      mode="zscore" : score centré-réduit par utilisateur (par défaut)
      mode="rang"   : percentile par utilisateur (égalités départagées par la popularité)
    α = 1 redonne exactement le classement du réseau seul.
    """
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha doit être entre 0 et 1")
    if mode not in ("zscore", "rang"):
        raise ValueError("mode doit être 'zscore' ou 'rang'")
    if mode == "zscore":
        a, b = zscore(dl), zscore(sem)
    else:
        a, b = to_rank(dl), to_rank(sem)
        if pop is not None:
            b = b + POP_TIEBREAK * to_rank(np.asarray(pop, dtype=float)[None, :])
    if alpha == 1.0:
        return a
    return alpha * a + (1 - alpha) * b


class HybridRecommender:
    """Combine les scores du réseau (déjà calculés) avec la connaissance de l'ontologie."""

    def __init__(self, kb, setup, dl_scores, variant="degre", alpha=1.0, mode="zscore"):
        self.kb, self.setup, self.dl = kb, setup, np.asarray(dl_scores)
        self.variant, self.alpha, self.mode = variant, float(alpha), mode
        self._sem = None

    @property
    def semantic(self):
        if self._sem is None:
            self._sem = semantic_scores(self.kb, self.setup, self.variant)
        return self._sem

    def scores(self):
        return blend(self.alpha, self.dl, self.semantic, self.setup["pop"], self.mode)

    def scores_for(self, dl_row, prefs):
        """Score pour un nouvel utilisateur : une ligne DL (candidats,) et ses UserPrefs."""
        sem = semantic_scores(self.kb, self.setup, self.variant, prefs=[prefs])
        return blend(self.alpha, np.asarray(dl_row)[None, :], sem, self.setup["pop"], self.mode)[0]

    def recommend(self, user_idx, seen_cols, k=10):
        """Top-k (movie_idx) pour un utilisateur de la base, hors films déjà vus."""
        s = self.scores()[user_idx].copy()
        s[list(seen_cols)] = -np.inf
        return self.setup["cand"][np.argsort(-s, kind="stable")[:k]]

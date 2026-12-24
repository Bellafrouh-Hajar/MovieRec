"""
MovieRec - Évaluation du classement (Precision, Recall, F1, NDCG @K) et bootstrap.

Protocole identique aux notebooks 05 à 07 : un film est pertinent s'il est noté 4 ou plus
dans le jeu évalué ; les films déjà vus (historique) sont exclus ; seuls les utilisateurs
ayant au moins un film pertinent sont évalués.
"""
import numpy as np
import pandas as pd
from scipy.stats import rankdata

K = 10
THRESHOLD = 4.0
DISCOUNTS = 1 / np.log2(np.arange(2, K + 2))


def to_rank(scores):
    """Rang percentile par utilisateur dans [0, 1] (égalités : rang moyen)."""
    n = scores.shape[1]
    return (rankdata(scores, axis=1, method="average") - 1) / max(n - 1, 1)


def per_user(scores, target, history, setup, seen=None):
    """Métriques par utilisateur ; `scores` : (utilisateurs, candidats)."""
    from ml.ncf import seen_mask
    mask = seen if seen is not None else seen_mask(history, setup)
    scores = np.where(mask, -np.inf, scores)
    relevant = target[target["rating"] >= THRESHOLD].groupby("user_idx")["movie_idx"].apply(set)
    rows = []
    for user, truth in relevant.items():
        top = setup["cand"][np.argsort(-scores[user], kind="stable")[:K]]
        hits = np.array([m in truth for m in top], dtype=float)
        p, r = hits.sum() / K, hits.sum() / len(truth)
        f1 = 2 * p * r / (p + r) if hits.sum() else 0.0
        ndcg = (hits * DISCOUNTS).sum() / DISCOUNTS[:min(len(truth), K)].sum()
        rows.append((p, r, f1, ndcg))
    return pd.DataFrame(rows, columns=["precision", "recall", "f1", "ndcg"], index=relevant.index)


def evaluate(scores, target, history, setup, seen=None):
    return per_user(scores, target, history, setup, seen).mean().to_dict()


def top_k(scores, setup, seen, k=K):
    """Indices de films (movie_idx) des k meilleurs candidats non vus, par utilisateur."""
    masked = np.where(seen, -np.inf, scores)
    order = np.argsort(-masked, axis=1, kind="stable")[:, :k]
    return setup["cand"][order]


def bootstrap(run_a, run_b, metric, n=2000, seed=0):
    """Différence moyenne A - B par utilisateur, avec intervalle de confiance à 95 %."""
    diff = (run_a[metric] - run_b.loc[run_a.index, metric]).to_numpy()
    rng = np.random.default_rng(seed)
    means = np.array([diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(n)])
    low, high = np.percentile(means, [2.5, 97.5])
    return {"difference": float(diff.mean()), "ic95_bas": float(low), "ic95_haut": float(high),
            "ecart_fiable": bool(low > 0 or high < 0)}

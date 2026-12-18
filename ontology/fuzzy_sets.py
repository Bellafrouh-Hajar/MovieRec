"""
MovieRec - Ensembles flous « faible / moyen / élevé » pour les préférences de genre.

Partition de Ruspini : pour tout score entre 0 et 1, la somme des trois degrés
d'appartenance vaut 1. Les points de croisement sont les terciles des scores
(calculés par populate_ontology.py et enregistrés dans fuzzy_config.json) : le
degré dominant coïncide donc avec l'ancien découpage en terciles, mais on
conserve en plus les trois degrés d'appartenance.

    faible : 1 jusqu'à t1 - d, décroît jusqu'à t1 + d
    moyen  : croît de t1 - d à t1 + d, 1 jusqu'à t2 - d, décroît jusqu'à t2 + d
    élevé  : croît de t2 - d à t2 + d, puis 1

avec d = CROSSOVER_RATIO * (t2 - t1) (demi-largeur de la zone de transition).

Ce module est réutilisé par le peuplement, la validation et, au J7, par les
règles floues et le générateur d'explications.
"""
import json
from pathlib import Path

LEVELS = ("faible", "moyen", "élevé")
CROSSOVER_RATIO = 0.3  # doit rester <= 0.5 pour que les zones de transition ne se chevauchent pas


def trapezoid(x, a, b, c, d):
    """Degré d'appartenance trapézoïdal : 0 hors de [a, d], 1 sur [b, c]."""
    if x < a or x > d:
        return 0.0
    if b <= x <= c:
        return 1.0
    if x < b:
        return (x - a) / (b - a)
    return (d - x) / (d - c)


def thresholds_from_scores(scores):
    """Terciles d'une série de scores : (t1, t2)."""
    return float(scores.quantile(1 / 3)), float(scores.quantile(2 / 3))


def fuzzy_sets(t1, t2, ratio=CROSSOVER_RATIO):
    """Paramètres (a, b, c, d) des trois trapèzes."""
    if not 0 < t1 < t2 <= 1:
        raise ValueError(f"Seuils invalides : t1={t1}, t2={t2}")
    if not 0 < ratio <= 0.5:
        raise ValueError("ratio doit être dans ]0 ; 0,5]")
    d = ratio * (t2 - t1)
    return {
        "faible": (0.0, 0.0, t1 - d, t1 + d),
        "moyen": (t1 - d, t1 + d, t2 - d, t2 + d),
        "élevé": (t2 - d, t2 + d, 1.0, 1.0),
    }


def memberships(score, t1, t2, ratio=CROSSOVER_RATIO):
    """Degrés d'appartenance {'faible': mu, 'moyen': mu, 'élevé': mu} pour un score."""
    score = min(max(float(score), 0.0), 1.0)
    return {name: trapezoid(score, *params) for name, params in fuzzy_sets(t1, t2, ratio).items()}


def dominant_level(mu):
    """Niveau au degré le plus élevé ; en cas d'égalité, le niveau le plus bas."""
    best = LEVELS[0]
    for name in LEVELS[1:]:
        if mu[name] > mu[best] + 1e-12:
            best = name
    return best


def degree_of(score, t1, t2, ratio=CROSSOVER_RATIO):
    """Degré dominant d'un score (équivalent aux terciles : <= t1 faible, <= t2 moyen)."""
    return dominant_level(memberships(score, t1, t2, ratio))


def save_config(path, t1, t2, min_films, ratio=CROSSOVER_RATIO):
    Path(path).write_text(json.dumps(
        {"t1": t1, "t2": t2, "crossover_ratio": ratio, "min_films": min_films},
        ensure_ascii=False, indent=2), encoding="utf-8")


def load_config(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

"""Tests unitaires des ensembles flous (ontology/fuzzy_sets.py). Lancement : pytest"""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ontology"))
from fuzzy_sets import (LEVELS, degree_of, dominant_level, fuzzy_sets,  # noqa: E402
                        memberships, thresholds_from_scores, trapezoid)

T1, T2 = 0.088, 0.223


def grid(n=1001):
    return [i / (n - 1) for i in range(n)]


def test_partition_de_ruspini():
    for x in grid():
        assert sum(memberships(x, T1, T2).values()) == pytest.approx(1.0, abs=1e-9)


def test_degres_entre_0_et_1():
    for x in grid():
        assert all(0.0 <= v <= 1.0 for v in memberships(x, T1, T2).values())


def test_extremes():
    assert degree_of(0.0, T1, T2) == "faible"
    assert degree_of(1.0, T1, T2) == "élevé"
    assert memberships(0.0, T1, T2)["faible"] == 1.0
    assert memberships(1.0, T1, T2)["élevé"] == 1.0


def test_croisement_aux_seuils_et_egalite_vers_le_bas():
    mu = memberships(T1, T1, T2)
    assert mu["faible"] == pytest.approx(0.5) and mu["moyen"] == pytest.approx(0.5)
    assert degree_of(T1, T1, T2) == "faible"      # comme « score <= t1 -> faible »
    assert degree_of(T2, T1, T2) == "moyen"       # comme « score <= t2 -> moyen »


def test_degre_dominant_identique_aux_terciles():
    for x in grid():
        expected = "faible" if x <= T1 else "moyen" if x <= T2 else "élevé"
        assert degree_of(x, T1, T2) == expected


def test_degre_dominant_croissant_avec_le_score():
    levels = [LEVELS.index(degree_of(x, T1, T2)) for x in grid()]
    assert levels == sorted(levels)


def test_trois_ensembles_et_validation_des_seuils():
    assert set(fuzzy_sets(T1, T2)) == set(LEVELS)
    with pytest.raises(ValueError):
        fuzzy_sets(0.3, 0.2)
    with pytest.raises(ValueError):
        fuzzy_sets(T1, T2, ratio=0.9)


def test_trapezoid_et_dominant():
    assert trapezoid(0.5, 0.0, 0.2, 0.8, 1.0) == 1.0
    assert trapezoid(0.1, 0.0, 0.2, 0.8, 1.0) == pytest.approx(0.5)
    assert dominant_level({"faible": 0.2, "moyen": 0.7, "élevé": 0.1}) == "moyen"


def test_terciles():
    t1, t2 = thresholds_from_scores(pd.Series(range(1, 101)) / 100)
    assert t1 < t2 and 0.33 < t1 < 0.35 and 0.66 < t2 < 0.68

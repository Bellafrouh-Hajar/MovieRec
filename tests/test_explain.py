"""Tests du générateur d'explications floues."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from ml.explain import MAX_REASONS, Explainer, fuzzy_and, fuzzy_or, ramp  # noqa: E402
from test_hybrid import make_kb  # noqa: E402


def test_ramp_and_operators():
    assert ramp(0.0, 0.2, 0.6) == 0 and ramp(1.0, 0.2, 0.6) == 1
    assert ramp(0.4, 0.2, 0.6) == pytest.approx(0.5)
    assert fuzzy_and(0.3, 0.8) == 0.3 and fuzzy_or(0.3, 0.8) == 0.8


def test_favorite_genre_reason():
    kb = make_kb()
    e = Explainer(kb).explain(kb.user_prefs(0), 0, 0.2)      # film Action, user 0 aime Action
    assert "beaucoup" in e.text and "Action" in e.text
    assert e.criteria["genre_favori"] == pytest.approx(1.0)


def test_discovery_rule():
    kb = make_kb()
    e = Explainer(kb).explain(kb.user_prefs(0), 2, 0.99)     # Drama inconnu mais DL très haut
    assert e.criteria["decouverte"] == pytest.approx(1.0)
    assert "découverte" in e.text


def test_no_reason_fallback():
    kb = make_kb()
    e = Explainer(kb).explain(kb.user_prefs(0), 2, 0.1)
    assert e.rules == [] and "réseau de neurones" in e.text


def test_at_most_three_reasons_and_degrees_in_range():
    kb = make_kb()
    n = np.full(4, 500.0); m = np.full(4, 4.5)
    e = Explainer(kb, n, m).explain(kb.user_prefs(0), 0, 0.99, liked=[3, 0, 3])
    assert len(e.rules) <= MAX_REASONS
    assert all(0.0 <= d <= 1.0 for d in e.criteria.values())

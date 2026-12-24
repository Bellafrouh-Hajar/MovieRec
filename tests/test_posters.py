"""Tests des affiches (TMDb simulé : aucun accès réseau)."""
import json
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app import posters  # noqa: E402


def fake_response(status=200, payload=None):
    r = MagicMock(status_code=status)
    r.json.return_value = payload or {}
    r.raise_for_status.side_effect = None if status < 400 else RuntimeError("erreur")
    return r


PAYLOAD = {"poster_path": "/p.jpg", "backdrop_path": "/b.jpg", "overview": "Résumé", "tagline": "Slogan", "runtime": 120}


def test_placeholder_is_a_valid_data_uri_and_stable():
    a, b = posters.placeholder("Toy Story", 1995), posters.placeholder("Toy Story", 1995)
    assert a == b and a.startswith("data:image/svg+xml;utf8,%3Csvg")
    assert posters.placeholder("Autre film") != a                      # couleur dépendant du titre


def test_placeholder_escapes_html():
    uri = posters.placeholder('<script>alert("x")</script>', float("nan"))
    assert "%3Cscript" not in uri and "%26lt%3Bscript" in uri


def test_image_url():
    assert posters.image_url("/p.jpg", "w342") == "https://image.tmdb.org/t/p/w342/p.jpg"
    assert posters.image_url(None) is None


def test_no_key_returns_nothing(tmp_path):
    assert posters.get_details(tmp_path, [1, 2], "") == {}


def test_get_details_uses_cache_and_api_key_param(tmp_path):
    (tmp_path / "data" / "processed").mkdir(parents=True)
    with patch("app.posters.requests.get", return_value=fake_response(payload=PAYLOAD)) as get:
        out = posters.get_details(tmp_path, [862, 862], "abc123")
        assert out[862]["poster"] == "/p.jpg" and out[862]["runtime"] == 120
        assert get.call_count == 1                                       # doublon ignoré
        assert get.call_args.kwargs["params"]["api_key"] == "abc123"
        posters.get_details(tmp_path, [862], "abc123")
        assert get.call_count == 1                                       # relu depuis le cache disque
    assert "862" in json.loads(posters.cache_path(tmp_path).read_text(encoding="utf-8"))


def test_long_token_uses_bearer_header(tmp_path):
    (tmp_path / "data" / "processed").mkdir(parents=True)
    with patch("app.posters.requests.get", return_value=fake_response(payload=PAYLOAD)) as get:
        posters.get_details(tmp_path, [1], "e" * 60)
        assert get.call_args.kwargs["headers"]["Authorization"].startswith("Bearer ")
        assert "api_key" not in get.call_args.kwargs["params"]


def test_network_failure_is_not_cached_but_404_is(tmp_path):
    (tmp_path / "data" / "processed").mkdir(parents=True)
    with patch("app.posters.requests.get", side_effect=OSError("réseau")):
        out = posters.get_details(tmp_path, [7], "k")
        assert out == {7: None}
    assert "7" not in posters.load_cache(tmp_path)                      # on réessaiera plus tard
    with patch("app.posters.requests.get", return_value=fake_response(status=404)):
        posters.get_details(tmp_path, [8], "k")
    assert posters.load_cache(tmp_path)["8"] == {}                       # film inconnu : mémorisé

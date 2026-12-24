"""
MovieRec - Affiches et résumés des films via TMDb (facultatif).

MovieLens ne fournit aucune image. `links.csv` donne l'identifiant TMDb de chaque film ;
avec une clé API gratuite (https://www.themoviedb.org/settings/api) l'application affiche
l'affiche, le résumé en français, la durée et une image de fond.

SANS CLÉ, l'application fonctionne quand même : une affiche est générée automatiquement
(dégradé de couleur + titre). La clé se range dans la variable d'environnement TMDB_API_KEY
ou dans `.streamlit/secrets.toml` (jamais dans Git).
"""
import hashlib
import json
import os
import textwrap
import threading
from concurrent.futures import ThreadPoolExecutor
from html import escape
from pathlib import Path
from urllib.parse import quote

import requests

API = "https://api.themoviedb.org/3/movie/{id}"
IMG = "https://image.tmdb.org/t/p/{size}{path}"
TIMEOUT = 6
_lock = threading.Lock()

PALETTES = [("#7f1d1d", "#1e1b4b"), ("#1e3a8a", "#0f172a"), ("#065f46", "#1e293b"), ("#7c2d12", "#312e81"),
            ("#581c87", "#0f172a"), ("#9f1239", "#1e1b4b"), ("#115e59", "#1e3a8a"), ("#854d0e", "#3b0764")]


def get_api_key():
    key = os.environ.get("TMDB_API_KEY", "").strip()
    if key:
        return key
    try:
        import streamlit as st
        return str(st.secrets.get("TMDB_API_KEY", "")).strip()
    except Exception:
        return ""


def cache_path(root):
    return Path(root) / "data" / "processed" / "tmdb_cache.json"


def load_cache(root):
    path = cache_path(root)
    try:
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    except (OSError, ValueError):
        return {}


def save_cache(root, cache):
    try:
        cache_path(root).write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
    except OSError:
        pass


def _request(tmdb_id, key):
    headers, params = {}, {"language": "fr-FR"}
    if len(key) > 40:                       # jeton « API Read Access » (v4)
        headers["Authorization"] = f"Bearer {key}"
    else:
        params["api_key"] = key
    return requests.get(API.format(id=tmdb_id), params=params, headers=headers, timeout=TIMEOUT)


def fetch_details(tmdb_id, key):
    """Détails utiles d'un film ; None si introuvable ; lève une exception si le réseau échoue."""
    r = _request(tmdb_id, key)
    if r.status_code == 404:
        return {}
    r.raise_for_status()
    d = r.json()
    return {"poster": d.get("poster_path"), "backdrop": d.get("backdrop_path"),
            "overview": d.get("overview") or "", "tagline": d.get("tagline") or "",
            "runtime": d.get("runtime") or 0}


def get_details(root, tmdb_ids, key, cache=None):
    """
    Détails pour une liste d'identifiants TMDb (en parallèle, avec cache disque).
    Un échec réseau n'est pas mis en cache (on réessaiera) ; un film inconnu l'est.
    """
    if not key:
        return {}
    cache = load_cache(root) if cache is None else cache
    wanted = [int(i) for i in tmdb_ids if i == i and i is not None]
    todo = [i for i in dict.fromkeys(wanted) if str(i) not in cache]

    def work(i):
        try:
            return i, fetch_details(i, key)
        except Exception:
            return i, None

    if todo:
        with ThreadPoolExecutor(max_workers=8) as pool:
            for i, d in pool.map(work, todo):
                if d is not None:
                    with _lock:
                        cache[str(i)] = d
        save_cache(root, cache)
    return {i: cache.get(str(i)) for i in wanted}


def image_url(path, size="w342"):
    return IMG.format(size=size, path=path) if path else None


def placeholder(title, year=None, width=300, height=450):
    """Affiche générée : dégradé (couleur fixée par le titre) + titre. Image SVG intégrée."""
    h = int(hashlib.md5(str(title).encode("utf-8")).hexdigest(), 16)
    c1, c2 = PALETTES[h % len(PALETTES)]
    lines = textwrap.wrap(str(title), 14)[:5] or [""]
    start = height // 2 - 14 * (len(lines) - 1)
    text = "".join(f'<text x="{width // 2}" y="{start + 30 * i}" text-anchor="middle" fill="#fff" '
                   f'font-family="Georgia,serif" font-size="25" font-weight="bold">{escape(line)}</text>'
                   for i, line in enumerate(lines))
    sub = f'<text x="{width // 2}" y="{height - 34}" text-anchor="middle" fill="#ffffffaa" ' \
          f'font-family="Arial" font-size="18">{int(year)}</text>' if year == year and year else ""
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">'
           f'<defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="{c1}"/>'
           f'<stop offset="1" stop-color="{c2}"/></linearGradient></defs>'
           f'<rect width="100%" height="100%" fill="url(#g)"/>'
           f'<rect x="12" y="12" width="{width - 24}" height="{height - 24}" fill="none" stroke="#ffffff33" stroke-width="2" rx="10"/>'
           f'{text}{sub}</svg>')
    return "data:image/svg+xml;utf8," + quote(svg)

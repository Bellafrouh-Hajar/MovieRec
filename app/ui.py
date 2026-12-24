"""MovieRec - Composants visuels Streamlit : cartes d'affiches, héros animé, fiche détaillée."""
import sys
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
import streamlit.components.v1 as components  # noqa: E402

from app import posters  # noqa: E402
from app.profiles import ProfileStore, default_path  # noqa: E402
from app.catalog import (load_catalog, load_links, load_ratings,  # noqa: E402
                         rating_distribution, similar_films, with_links)
from app.theme import JS, build_css  # noqa: E402

HERO_SECONDS = 6          # durée d'une diapositive (doit correspondre à theme.py : 6s)


def current_mode():
    return st.session_state.get("mode", "dark")


def _inject_js():
    """Exécute le script des effets de souris. Streamlit récent : st.html ; sinon : iframe invisible."""
    import inspect
    if "unsafe_allow_javascript" in inspect.signature(st.html).parameters:
        st.html(JS, unsafe_allow_javascript=True)
    else:
        components.html(JS, height=0)


def inject_theme():
    st.markdown(build_css(current_mode()), unsafe_allow_html=True)
    _inject_js()


@st.cache_resource(show_spinner="Chargement de l'ontologie…")
def get_kb():
    """Base de connaissances lue dans l'ontologie (None si le fichier est absent)."""
    path = ROOT / "ontology" / "movierec.owl"
    if not path.exists():
        return None
    from ml.knowledge import KnowledgeBase
    return KnowledgeBase.from_ontology(path)


@st.cache_resource(show_spinner="Préparation du moteur de recommandation…")
def get_engines():
    """Moteurs de recommandation : démarrage à froid (toujours) et hybride MovieLens (si dl_scores.npy existe)."""
    import json
    import numpy as np
    from app.recommend import ColdStartRecommender, MovieLensRecommender, dl_path
    kb = get_kb()
    if kb is None:
        return None
    catalog, ratings = load_app_data()
    engines = {"kb": kb, "cold": ColdStartRecommender(kb, catalog, ratings), "ml": None, "alpha": None}
    path = dl_path(ROOT)
    cand_path = path.with_name("dl_scores_cand.npy")
    if path.exists() and cand_path.exists():
        config = json.loads((ROOT / "ml" / "models" / "hybrid_config.json").read_text(encoding="utf-8"))
        engines["alpha"] = config["alpha_hybride"]
        engines["ml"] = MovieLensRecommender(kb, np.load(path), np.load(cand_path), alpha=config["alpha_hybride"],
                                             variant=config["variante_semantique"], mode=config["mise_a_echelle"])
    return engines


def get_store():
    return ProfileStore(default_path(ROOT))


def active_profile():
    """('mine', id_profil) | ('ml', indice_utilisateur) | None."""
    return st.session_state.get("profile_ref")


def profile_label():
    ref = active_profile()
    if not ref:
        return None
    if ref[0] == "mine":
        store = get_store()
        return store.get(ref[1])["name"] if store.exists(ref[1]) else None
    kb = get_kb()
    return f"Utilisateur MovieLens {int(kb.user_ids[ref[1]])}" if kb is not None else None


def topbar():
    """Logo à gauche, interrupteur clair / sombre à droite."""
    left, right = st.columns([5, 1], vertical_alignment="center")
    label = profile_label()
    pill = f'<div><span class="mr-pill">Profil : {escape(label)}</span></div>' if label else ""
    left.markdown('<div class="mr-brand">MOVIEREC</div>'
                  f'<div class="mr-brand-sub">Recommandation de films hybride et explicable</div>{pill}', unsafe_allow_html=True)
    with right:
        def flip():
            st.session_state["mode"] = "light" if st.session_state.get("light_switch") else "dark"
        st.toggle("Mode clair", value=current_mode() == "light", key="light_switch", on_change=flip)


# ------------------------------------------------------------------ données
@st.cache_data(show_spinner="Chargement du catalogue…")
def load_app_data():
    ratings = load_ratings(ROOT)
    catalog = with_links(load_catalog(ROOT, ratings), load_links(ROOT))
    return catalog, ratings


@st.cache_data(ttl=900, show_spinner=False)
def details_for(tmdb_ids: tuple, key: str):
    return posters.get_details(ROOT, tmdb_ids, key)


def get_details(df):
    key = posters.get_api_key()
    if not key or "tmdbId" not in df:
        return {}
    ids = tuple(int(i) for i in df["tmdbId"].dropna())
    return details_for(ids, key)


def _detail(row, details):
    return details.get(int(row["tmdbId"])) if pd.notna(row.get("tmdbId")) else None


def poster_src(row, details, size="w342"):
    d = _detail(row, details)
    url = posters.image_url(d.get("poster"), size) if d else None
    return url or posters.placeholder(row["display_title"], row["year"])


def stars(row):
    return f"★ {row['mean_rating']:.1f}" if pd.notna(row["mean_rating"]) else "—"


def chips(genres):
    return "".join(f'<span class="mr-chip">{escape(g)}</span>' for g in genres)


def section(title):
    st.markdown(f'<div class="mr-section">{escape(title)}</div>', unsafe_allow_html=True)


def card_html(row, details, i=0):
    year = f"{int(row['year'])}" if pd.notna(row["year"]) else "année ?"
    genres = ", ".join(row["genres"][:2]) if row["genres"] else "—"
    badge = f'<span class="mr-badge">{stars(row)}</span>' if pd.notna(row["mean_rating"]) else ""
    return (f'<div class="mr-card" style="--i:{i}"><div class="mr-poster"><img loading="lazy" src="{poster_src(row, details)}" '
            f'alt="{escape(row["display_title"])}">{badge}</div><div class="mr-info">'
            f'<div class="mr-title">{escape(row["display_title"])}</div>'
            f'<div class="mr-meta">{year} · {escape(genres)}</div></div></div>')


def film_grid(df, prefix, columns=6, note=None):
    """Grille d'affiches animée ; chaque carte a un bouton qui ouvre la fiche du film.
    `note` : nom d'une colonne dont la valeur est affichée sous l'affiche (ex. le score)."""
    details = get_details(df)
    records = df.to_dict("records")
    for start in range(0, len(records), columns):
        for k, (col, row) in enumerate(zip(st.columns(columns), records[start:start + columns])):
            with col:
                st.markdown(card_html(row, details, start + k), unsafe_allow_html=True)
                if note:
                    st.markdown(f'<div class="mr-muted" style="text-align:center">{escape(str(row[note]))}</div>',
                                unsafe_allow_html=True)
                if st.button("Voir la fiche", key=f"{prefix}_{row['movie_idx']}"):
                    film_dialog(int(row["movie_idx"]))


# ------------------------------------------------------------------ éléments d'accueil
def _title_size(title):
    """Taille du titre du carrousel selon sa longueur (évite les titres sur 4 lignes)."""
    n = len(title)
    return "clamp(2.4rem,5.2vw,4.6rem)" if n <= 18 else "clamp(2rem,3.9vw,3.3rem)" if n <= 32 else "clamp(1.7rem,3vw,2.5rem)"


def hero_carousel(rows):
    """Carrousel plein écran qui défile tout seul (CSS pur) : une diapositive toutes les 6 secondes."""
    n = len(rows)
    details = get_details(pd.DataFrame(rows))
    slides, dots = [], []
    for k, row in enumerate(rows):
        d = _detail(row, details)
        backdrop = posters.image_url(d.get("backdrop"), "w1280") if d else None
        bg = (f"background-image:url('{backdrop}')" if backdrop else
              "background-image:linear-gradient(125deg,#7f1d4d,#312e81 55%,#0e7490)")
        overview = (d or {}).get("overview") or "Un des films les mieux notés du catalogue, à découvrir ou à revoir."
        overview = overview if len(overview) < 260 else overview[:257].rsplit(" ", 1)[0] + "…"
        year = f"{int(row['year'])}" if pd.notna(row["year"]) else ""
        slides.append(
            f'<div class="mr-slide" style="--k:{k}"><div class="mr-slide-bg" style="--k:{k};{bg}"></div><div class="mr-slide-ov"></div><div class="mr-slide-num">{k + 1:02d}</div>'
            f'<div class="mr-slide-body"><div class="mr-kicker">À l\'affiche · {k + 1} / {n}</div>'
            f'<div class="mr-hero-title" style="--fs:{_title_size(row["display_title"])}">{escape(row["display_title"])}</div>'
            f'<div class="mr-hero-meta"><span class="mr-score">{stars(row)}</span><span class="mr-muted">{year} · {row["n_ratings"]} notes</span></div>'
            f'<div style="margin-top:.7rem">{chips(row["genres"])}</div><div class="mr-hero-text">{escape(overview)}</div></div></div>')
        dots.append(f'<i style="--k:{k}"></i>')
    st.markdown(f'<div class="mr-hero" style="--cycle:{n * HERO_SECONDS}s">{"".join(slides)}'
                f'<div class="mr-progress"></div><div class="mr-dots">{"".join(dots)}</div></div>', unsafe_allow_html=True)


def stats_html(items):
    cells = "".join(f'<div class="mr-stat" style="--i:{i}"><b style="--to:{int(v)}">&#8203;</b><span>{escape(label)}</span></div>'
                    for i, (label, v) in enumerate(items))
    st.markdown(f'<div class="mr-stats">{cells}</div>', unsafe_allow_html=True)


def marquee(titles):
    items = "".join(f"<span>{escape(t)}</span><em></em>" for t in titles)
    st.markdown(f'<div class="mr-marquee"><div class="mr-track">{items}{items}</div></div>', unsafe_allow_html=True)


def rating_bars(dist):
    """Histogramme animé des notes (HTML/CSS : suit le thème clair ou sombre)."""
    peak = max(int(dist.max()), 1)
    bars = "".join(f'<div class="mr-bar" title="{v} notes"><i style="--h:{max(int(v) / peak * 100, 2):.0f}%;--i:{i}"></i></div>'
                   for i, v in enumerate(dist))
    axis = "".join(f"<span>{x:g}</span>" for x in dist.index)
    return f'<div class="mr-bars">{bars}</div><div class="mr-axis">{axis}</div>'


# ------------------------------------------------------------------ fiche film
@st.dialog("Fiche du film", width="large")
def film_dialog(movie_idx):
    catalog, ratings = load_app_data()
    row = catalog.loc[catalog["movie_idx"] == movie_idx].iloc[0]
    details = get_details(pd.DataFrame([row]))
    d = _detail(row, details)
    left, right = st.columns([1, 2], gap="large")
    with left:
        st.markdown(f'<div class="mr-card"><div class="mr-poster"><img src="{poster_src(row, details, "w500")}"></div></div>',
                    unsafe_allow_html=True)
    with right:
        year = f"{int(row['year'])}" if pd.notna(row["year"]) else "année inconnue"
        runtime = f" · {d['runtime']} min" if d and d.get("runtime") else ""
        st.markdown(f'<div class="mr-hero-title" style="font-size:2.6rem">{escape(row["display_title"])}</div>', unsafe_allow_html=True)
        st.markdown(f'<span class="mr-score">{stars(row)} / 5</span> &nbsp; <span class="mr-muted">{year}{runtime} · '
                    f'{row["n_ratings"]} notes</span>', unsafe_allow_html=True)
        st.markdown(chips(row["genres"]), unsafe_allow_html=True)
        if d and d.get("tagline"):
            st.markdown(f"*{d['tagline']}*")
        st.write((d or {}).get("overview") or "Résumé indisponible (clé TMDb non configurée).")
        links = []
        if pd.notna(row.get("imdbId")):
            links.append(f"[IMDb](https://www.imdb.com/title/tt{int(row['imdbId']):07d}/)")
        if pd.notna(row.get("tmdbId")):
            links.append(f"[TMDb](https://www.themoviedb.org/movie/{int(row['tmdbId'])})")
        if links:
            st.markdown(" · ".join(links))
    ref = active_profile()
    if ref and ref[0] == "mine" and get_store().exists(ref[1]):
        st.markdown(f"**Ma note** ({escape(profile_label())})")
        star_widget(ref[1], int(row["movieId"]), f"dlg_star_{ref[1]}_{int(row['movieId'])}")
    elif not ref:
        st.caption("Créez un profil dans l'onglet « Mon profil » pour noter ce film.")
    if row["n_ratings"] > 0:
        st.caption("Répartition des notes des utilisateurs")
        st.markdown(rating_bars(rating_distribution(ratings, int(row["movieId"]))), unsafe_allow_html=True)
    sim = similar_films(catalog, movie_idx, k=6)
    if not sim.empty:
        section("Films similaires")
        sdet = get_details(sim)
        for col, (i, r) in zip(st.columns(6), enumerate(sim.to_dict("records"))):
            with col:
                st.markdown(card_html(r, sdet, i), unsafe_allow_html=True)


# ------------------------------------------------------------------ profil : notes et genres
def star_widget(pid, movie_id, key):
    """Cinq étoiles cliquables ; la note est enregistrée tout de suite dans le profil."""
    import inspect
    store = get_store()
    current = store.ratings(pid).get(int(movie_id))

    def save():
        value = st.session_state.get(key)
        if value is None:
            store.unrate(pid, movie_id)
        else:
            store.rate(pid, movie_id, value + 1)

    kwargs = {}
    if current and "default" in inspect.signature(st.feedback).parameters:
        kwargs["default"] = max(0, min(4, int(round(current)) - 1))
    st.feedback("stars", key=key, on_change=save, **kwargs)


LEVELS = ("faible", "moyen", "élevé")


def genre_bars(genres, score, mu, limit=10):
    """Barres animées des genres préférés ; la couleur et le libellé donnent le niveau flou dominant."""
    import numpy as np
    order = [i for i in np.argsort(-np.nan_to_num(score, nan=-1)) if np.isfinite(score[i])][:limit]
    if not order:
        return ""
    top = max(score[order[0]], 1e-9)
    rows = []
    for rank, i in enumerate(order):
        level = int(np.argmax(mu[i]))                       # égalité : niveau le plus bas
        css = ("faible", "moyen", "eleve")[level]
        parts = [j for j in range(3) if mu[i][j] > 0.005]
        degrees = "<br>" + " · ".join(f"{LEVELS[j]} {mu[i][j] * 100:.0f} %" for j in parts) if len(parts) > 1 else ""
        rows.append(f'<div class="mr-grow" style="--i:{rank}"><div class="mr-gname">{escape(genres[i])}</div>'
                    f'<div class="mr-gtrack"><div class="mr-gfill {css}" style="--w:{score[i] / top * 100:.0f}%;--i:{rank}"></div></div>'
                    f'<div class="mr-glevel"><b>{LEVELS[level]}</b>{degrees}</div></div>')
    return f'<div class="mr-gbars">{"".join(rows)}</div>'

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


DESIGN_CSS = """
<style>
/* ---------- bandeau du haut ---------- */
.rc-hero{position:relative;overflow:hidden;border-radius:26px;padding:1.6rem 1.9rem;margin:.2rem 0 1.2rem;
  background:linear-gradient(120deg,rgba(255,61,113,.16),rgba(99,102,241,.14) 55%,rgba(34,211,238,.12)),var(--glass);
  border:1px solid var(--border);backdrop-filter:blur(14px);animation:fadeup .7s both cubic-bezier(.2,.8,.2,1)}
.rc-hero:before{content:"";position:absolute;right:-60px;top:-60px;width:260px;height:260px;border-radius:50%;
  background:radial-gradient(circle,rgba(255,61,113,.35),transparent 65%);filter:blur(8px);pointer-events:none}
.rc-kicker{font-size:.74rem;letter-spacing:.22em;text-transform:uppercase;color:var(--muted)!important}
.rc-title{font-family:'Outfit',sans-serif;font-weight:800;font-size:clamp(1.6rem,3vw,2.3rem);line-height:1.1;margin:.3rem 0 .5rem}
.rc-title b{background:var(--accent-grad);-webkit-background-clip:text;background-clip:text;color:transparent!important}
.rc-method{color:var(--muted)!important;font-size:.9rem;line-height:1.5;max-width:880px}
.rc-pills{display:flex;gap:.6rem;flex-wrap:wrap;margin-top:.9rem}
.rc-pill{padding:.28rem .85rem;border-radius:999px;border:1px solid var(--border);background:var(--glass);font-size:.78rem;font-weight:700}
.rc-pill b{background:var(--accent-grad);-webkit-background-clip:text;background-clip:text;color:transparent!important;margin-right:.3rem}

/* ---------- carte de recommandation ---------- */
.rc-card{position:relative;border-radius:20px;overflow:hidden;background:var(--surface);border:1px solid var(--border);
  box-shadow:0 14px 34px var(--shadow);animation:fadeup .65s calc(var(--i)*70ms) both cubic-bezier(.2,.8,.2,1);
  transition:transform .35s cubic-bezier(.2,.8,.2,1),box-shadow .35s}
.rc-card:hover{transform:translateY(-6px);box-shadow:0 26px 54px var(--shadow),0 0 0 1px rgba(255,61,113,.55)}
.rc-poster{position:relative;aspect-ratio:2/3;background:var(--surface2);overflow:hidden}
.rc-poster img{width:100%;height:100%;object-fit:cover;display:block;transition:transform .8s cubic-bezier(.2,.8,.2,1)}
.rc-card:hover .rc-poster img{transform:scale(1.07)}
.rc-poster:after{content:"";position:absolute;inset:auto 0 0 0;height:55%;background:linear-gradient(transparent,rgba(5,6,10,.92));pointer-events:none}
.rc-rank{position:absolute;left:12px;bottom:4px;z-index:2;font-family:'Outfit',sans-serif;font-weight:800;font-size:3.6rem;line-height:1;
  color:transparent!important;-webkit-text-stroke:2px rgba(255,255,255,.85);letter-spacing:-.04em}
.rc-star{position:absolute;right:10px;top:10px;z-index:2;background:rgba(8,9,14,.78);color:#fbbf24!important;font-weight:800;font-size:.8rem;
  padding:.2rem .6rem;border-radius:999px;backdrop-filter:blur(6px)}
.rc-ring{position:absolute;left:10px;top:10px;z-index:2;width:46px;height:46px;border-radius:50%;display:grid;place-items:center;
  background:conic-gradient(#ff3d71 calc(var(--p)*1%),rgba(255,255,255,.18) 0);backdrop-filter:blur(6px)}
.rc-ring span{width:36px;height:36px;border-radius:50%;display:grid;place-items:center;background:rgba(8,9,14,.88);
  color:#fff!important;font-weight:800;font-size:.72rem}
.rc-body{padding:.8rem .9rem .5rem}
.rc-name{font-weight:700;font-size:.95rem;line-height:1.25;height:2.5em;overflow:hidden;display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical}
.rc-meta{color:var(--muted)!important;font-size:.78rem;margin:.25rem 0 .55rem;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.rc-why{display:flex;align-items:center;gap:.4rem;min-height:2rem;margin-bottom:.1rem}
.rc-tag{display:inline-block;max-width:100%;padding:.24rem .75rem;border-radius:999px;font-size:.74rem;font-weight:800;letter-spacing:.03em;
  background:var(--accent-grad);color:#fff!important;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.rc-tag.soft{background:var(--glass);border:1px solid var(--border);color:var(--text)!important}

/* ---------- boutons alignés sous la carte ---------- */
[class*="st-key-rc_"] [data-testid="stHorizontalBlock"]{gap:.5rem!important;margin-top:.55rem}
[class*="st-key-rc_"] [data-testid="stHorizontalBlock"]{width:100%!important}
[class*="st-key-rc_"] [data-testid="stColumn"]{min-width:0!important;flex:1 1 0!important;width:100%!important}
[class*="st-key-rc_"] [data-testid="stColumn"] > div,[class*="st-key-rc_"] [data-testid="stElementContainer"],
[class*="st-key-rc_"] .stButton,[class*="st-key-rc_"] [data-testid="stPopover"],[class*="st-key-rc_"] [data-testid="stPopover"] > div,
[class*="st-key-rc_"] [data-testid="stLayoutWrapper"],[class*="st-key-rc_"] [data-testid="stVerticalBlock"]{width:100%!important}
[class*="st-key-rc_"] button{width:100%!important;height:40px;min-height:40px;padding:0 .4rem!important;font-size:.82rem!important;font-weight:700!important;
  border-radius:12px!important;white-space:nowrap}
[class*="st-key-rc_"] [data-testid="stPopover"] button{background:var(--accent-grad)!important;border:none!important}
[class*="st-key-rc_"] [data-testid="stPopover"] button,[class*="st-key-rc_"] [data-testid="stPopover"] button *{color:#fff!important}
[class*="st-key-rc_"] [data-testid="stPopover"]{width:100%}
[class*="st-key-rc_"] [data-testid="stPopover"] button svg{display:none}
[class*="st-key-rc_"] .stButton button:hover{border-color:#ff3d71!important}

/* ---------- fenêtre « Pourquoi ? » ---------- */
[data-testid="stPopoverBody"]{min-width:min(470px,92vw)!important;border-radius:20px!important;background:var(--bg)!important;
  border:1px solid var(--border)!important;box-shadow:0 30px 80px var(--shadow)!important}
.rc-pop-title{font-family:'Outfit',sans-serif;font-weight:800;font-size:1.15rem;margin-bottom:.5rem}
.rc-reason{display:flex;gap:.7rem;align-items:flex-start;padding:.6rem .8rem;margin:.4rem 0;border-radius:14px;background:var(--glass);border:1px solid var(--border)}
.rc-reason i{font-style:normal;flex:none;min-width:48px;text-align:center;padding:.15rem .5rem;border-radius:999px;font-weight:800;font-size:.75rem;
  background:var(--accent-grad);color:#fff!important}
.rc-reason span{font-size:.9rem;line-height:1.45}
.rc-bar{display:grid;grid-template-columns:140px 1fr 42px;gap:.6rem;align-items:center;margin:.3rem 0;font-size:.78rem}
.rc-bar .t{height:8px;border-radius:999px;background:var(--surface2);overflow:hidden;border:1px solid var(--border)}
.rc-bar .t i{display:block;height:100%;width:var(--w);border-radius:999px;background:var(--accent-grad);animation:barx 1s both cubic-bezier(.2,.8,.2,1)}
.rc-bar.off .t i{background:var(--muted);opacity:.5}
.rc-bar em{font-style:normal;color:var(--muted)!important;text-align:right}

/* ---------- en-tête de page commun ---------- */
.rc-hero.slim{padding:1.2rem 1.7rem}

/* ---------- barre de navigation ---------- */
[data-testid="stMainBlockContainer"],.stMainBlockContainer{padding-top:1rem!important}
[data-testid="stLayoutWrapper"]:has(> .st-key-navbar){position:sticky;top:.6rem;z-index:990}
.st-key-navbar{background:color-mix(in srgb,var(--bg) 92%,transparent);border:1px solid var(--border);border-radius:22px;padding:.55rem 1rem;
  backdrop-filter:blur(18px) saturate(1.4);-webkit-backdrop-filter:blur(18px) saturate(1.4);
  box-shadow:0 16px 50px var(--shadow);margin:0 0 1.4rem;position:relative;overflow:hidden}
.st-key-navbar:before{content:"";position:absolute;left:0;right:0;top:0;height:2px;background:var(--accent-grad);background-size:220% 100%;animation:flow 6s linear infinite}
.st-key-navbar:after{content:"";position:absolute;inset:0;pointer-events:none;background:radial-gradient(500px 120px at var(--mx,20%) -40%,rgba(255,61,113,.16),transparent 70%)}
.st-key-navbar [data-testid="stHorizontalBlock"]{gap:.35rem!important;flex-wrap:nowrap!important}
.st-key-navbar [data-testid="stColumn"]{min-width:0!important}
.nv-brand{display:flex;align-items:center;gap:.75rem}
.nv-brand .mr-brand{font-size:1.45rem!important;letter-spacing:.28em!important;line-height:1.05}
.nv-brand .mr-brand-sub{font-size:.66rem;margin-top:.1rem;letter-spacing:.12em}
.nv-logo{position:relative;width:40px;height:40px;flex:none;border-radius:13px;background:var(--accent-grad);display:grid;place-items:center;
  box-shadow:0 8px 24px rgba(255,61,113,.45);animation:nvpulse 3.2s ease-in-out infinite}
.nv-logo i{position:absolute;width:7px;height:7px;border-radius:50%;background:#fff;opacity:.95}
.nv-logo i:nth-child(1){top:9px;left:9px}.nv-logo i:nth-child(2){bottom:9px;right:9px}.nv-logo i:nth-child(3){width:12px;height:12px;background:transparent;border:2px solid #fff}
@keyframes nvpulse{0%,100%{transform:rotate(-4deg) scale(1)}50%{transform:rotate(4deg) scale(1.06)}}
.st-key-navbar [data-testid="stPageLink"] a,.st-key-navbar [data-testid="stPageLink-NavLink"]{position:relative;justify-content:center;width:100%;
  padding:.55rem .4rem!important;border-radius:14px!important;font-weight:700!important;font-size:.88rem;color:var(--text)!important;
  text-decoration:none!important;transition:transform .25s cubic-bezier(.2,.8,.2,1),background .25s,box-shadow .25s;white-space:nowrap}
.st-key-navbar [data-testid="stPageLink"] a *,.st-key-navbar [data-testid="stPageLink-NavLink"] *{color:inherit!important;font-weight:700!important}
.st-key-navbar [data-testid="stPageLink-NavLink"]:hover{transform:translateY(-2px);background:var(--glass);box-shadow:0 8px 22px var(--shadow),inset 0 0 0 1px var(--border)}
.st-key-navbar [data-testid="stPageLink-NavLink"]:after{content:"";position:absolute;left:22%;right:22%;bottom:3px;height:3px;border-radius:3px;background:var(--accent-grad);
  transform:scaleX(0);transition:transform .3s cubic-bezier(.2,.8,.2,1)}
.st-key-navbar [data-testid="stPageLink-NavLink"]:hover:after{transform:scaleX(1)}
.nv-active{text-align:center;padding:.55rem .6rem;border-radius:14px;font-weight:800;font-size:.9rem;color:#fff!important;white-space:nowrap;
  background:var(--accent-grad);background-size:200% 100%;box-shadow:0 10px 28px rgba(255,61,113,.45);animation:nvglow 3s ease-in-out infinite,flow 6s linear infinite}
@keyframes nvglow{0%,100%{box-shadow:0 10px 28px rgba(255,61,113,.40)}50%{box-shadow:0 10px 36px rgba(99,102,241,.55)}}
.nv-noprofile{color:var(--muted)!important;font-size:.78rem;letter-spacing:.06em}
.st-key-navbar .mr-pill{margin:0;max-width:100%;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
@media (max-width:1100px){.nv-brand .mr-brand-sub{display:none}.nv-brand .mr-brand{font-size:1.1rem!important;letter-spacing:.14em!important}}

/* ---------- boutons colorés (tous les boutons de l'application) ---------- */
.stButton button,[data-testid="stFormSubmitButton"] button{border:1px solid transparent!important;
  background:linear-gradient(var(--surface),var(--surface)) padding-box,var(--accent-grad) border-box!important;
  font-weight:700!important;transition:transform .2s,box-shadow .2s,filter .2s}
.stButton button:hover,[data-testid="stFormSubmitButton"] button:hover{transform:translateY(-2px);box-shadow:0 10px 26px rgba(255,61,113,.35)}
.stButton button:disabled{opacity:.45}
[class*="st-key-rc_"] .stButton button{background:linear-gradient(120deg,#6366f1,#22d3ee)!important;border:none!important;color:#fff!important;
  box-shadow:0 8px 20px rgba(34,211,238,.28)}
[class*="st-key-rc_"] .stButton button *{color:#fff!important}
[class*="st-key-rc_"] .stButton button:hover{filter:brightness(1.1);box-shadow:0 12px 28px rgba(99,102,241,.5)}
[class*="st-key-rc_"] [data-testid="stPopover"] button{background:linear-gradient(120deg,#ff3d71,#ff8a3d)!important;box-shadow:0 8px 20px rgba(255,61,113,.32)}
[class*="st-key-rc_"] [data-testid="stPopover"] button:hover{filter:brightness(1.1);box-shadow:0 12px 28px rgba(255,138,61,.5)}
/* ---------- pastilles de genres et contrôle segmenté (clair et sombre) ---------- */
button[data-variant="pills"],button[data-variant="segmented_control"]{background:var(--glass)!important;border:1px solid var(--border)!important;color:var(--text)!important}
button[data-variant="pills"] *,button[data-variant="segmented_control"] *{color:var(--text)!important}
button[data-variant="pills"]{border-radius:999px!important}
button[data-variant="pills"]:hover,button[data-variant="segmented_control"]:hover{border-color:#ff3d71!important}
button[data-variant="pills"][aria-pressed="true"],button[data-variant="segmented_control"][aria-checked="true"]{background:var(--accent-grad)!important;border-color:transparent!important}
button[data-variant="pills"][aria-pressed="true"] *,button[data-variant="segmented_control"][aria-checked="true"] *{color:#fff!important}
/* ---------- panneau de filtres ---------- */
[class*="st-key-filters_"]{background:var(--glass);border:1px solid var(--border);border-radius:22px;padding:1rem 1.2rem .4rem;
  backdrop-filter:blur(12px);margin-bottom:1.1rem}
[class*="st-key-filters_"] [data-testid="stExpander"] details{background:transparent;border:none!important}
/* ---------- carte sans boutons « Pourquoi » : un seul bouton pleine largeur ---------- */
[class*="st-key-rc_"] .stButton{margin-top:.55rem}
[class*="st-key-rc_"] [data-testid="stHorizontalBlock"] .stButton{margin-top:0}
[class*="st-key-rc_"] [data-testid="stFeedback"],[class*="st-key-rc_"] [data-testid="stButtonGroup"]{display:flex;justify-content:center;margin-top:.55rem}
</style>
"""


def inject_theme():
    st.markdown(build_css(current_mode()), unsafe_allow_html=True)
    st.markdown(DESIGN_CSS, unsafe_allow_html=True)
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
    from app.explanations import AppExplainer
    cold = ColdStartRecommender(kb, catalog, ratings)
    engines = {"kb": kb, "cold": cold, "ml": None, "alpha": None, "explainer": AppExplainer(kb, catalog, cold)}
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


PAGES = []     # rempli par app/main.py : les pages de l'application (pour la barre de navigation)


def topbar(active=None):
    """Barre de navigation fixe : logo, pages, profil actif et interrupteur clair / sombre.
    `active` : url_path de la page affichée (mise en avant dans la barre)."""
    label = profile_label()
    with st.container(key="navbar"):
        widths = [2.5, 1.0, 1.1, 1.1, 1.75, 1.9, 1.4] if len(PAGES) == 4 else [2.5] + [1.2] * len(PAGES) + [2, 1.4] if PAGES else [5, 1]
        cols = st.columns(widths, vertical_alignment="center", gap="small")
        cols[0].markdown('<div class="nv-brand"><span class="nv-logo"><i></i><i></i><i></i></span>'
                         '<span><div class="mr-brand">MOVIEREC</div>'
                         '<div class="mr-brand-sub">Recommandation de films</div></span></div>', unsafe_allow_html=True)
        for col, page in zip(cols[1:1 + len(PAGES)], PAGES):
            with col:
                if (page.url_path or "accueil") == active:
                    st.markdown(f'<div class="nv-active">{escape(page.title)}</div>', unsafe_allow_html=True)
                else:
                    st.page_link(page, label=page.title)
        if PAGES:
            cols[-2].markdown(f'<div style="text-align:right"><span class="mr-pill">{escape(label)}</span></div>' if label
                              else '<div style="text-align:right"><span class="nv-noprofile">Aucun profil</span></div>',
                              unsafe_allow_html=True)
        with cols[-1]:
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


def movie_card(row, details, i=0, tags="", rel=None, rank=True):
    """Carte de film (style commun à toutes les pages). `tags` : HTML des étiquettes ; `rel` : cercle d'affinité 0-100."""
    star = f'<span class="rc-star">&#9733; {row["mean_rating"]:.1f}</span>' if pd.notna(row["mean_rating"]) else ""
    year = f"{int(row['year'])}" if pd.notna(row["year"]) else "année ?"
    genres = ", ".join(row["genres"][:2]) if row["genres"] else "—"
    if not tags:
        tags = f'<span class="rc-tag soft">{int(row["n_ratings"]):,} notes</span>'.replace(",", " ")
    ring = f'<div class="rc-ring" style="--p:{rel:.0f}"><span>{rel:.0f}</span></div>' if rel is not None else ""
    number = f'<div class="rc-rank">{i + 1:02d}</div>' if rank else ""
    return (f'<div class="rc-card" style="--i:{i % 12}"><div class="rc-poster">'
            f'<img loading="lazy" src="{poster_src(row, details)}" alt="{escape(row["display_title"])}">{ring}{star}{number}</div>'
            f'<div class="rc-body"><div class="rc-name">{escape(row["display_title"])}</div>'
            f'<div class="rc-meta">{year} · {escape(genres)}</div><div class="rc-why">{tags}</div></div></div>')


def film_grid(df, prefix, columns=6, rank=False):
    """Grille de cartes ; chaque carte a un bouton « Fiche » pleine largeur qui ouvre la fiche du film."""
    details = get_details(df)
    records = df.to_dict("records")
    for start in range(0, len(records), columns):
        for col, (k, row) in zip(st.columns(columns, gap="medium"), enumerate(records[start:start + columns])):
            with col:
                st.markdown(movie_card(row, details, start + k, rank=rank), unsafe_allow_html=True)
                with st.container(key=f"rc_{prefix}_{start + k}"):
                    if st.button("Fiche", key=f"{prefix}_{row['movie_idx']}"):
                        film_dialog(int(row["movie_idx"]))


def page_hero(kicker, title, accent="", text="", pills=()):
    """Bandeau d'en-tête commun : petit titre, grand titre (avec un mot en dégradé), texte, pastilles."""
    pill_html = "".join(f'<span class="rc-pill"><b>{escape(str(v))}</b>{escape(label)}</span>' for v, label in pills)
    st.markdown(f'<div class="rc-hero"><div class="rc-kicker">{escape(kicker)}</div>'
                f'<div class="rc-title">{escape(title)} <b>{escape(accent)}</b></div>'
                + (f'<div class="rc-method">{escape(text)}</div>' if text else "")
                + (f'<div class="rc-pills">{pill_html}</div>' if pills else "") + '</div>', unsafe_allow_html=True)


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

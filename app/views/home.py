"""Page d'accueil : carrousel animé, compteurs, ruban défilant et rayons."""
import datetime as dt

import streamlit as st

from app import posters
from app.catalog import all_genres, shelf
from app.ui import film_grid, hero_carousel, load_app_data, marquee, section, stats_html, topbar


def render():
    topbar("accueil")
    catalog, ratings = load_app_data()
    if not posters.get_api_key():
        st.info("Affiches générées automatiquement. Pour afficher les vraies affiches et les résumés, "
                "ajoutez une clé TMDb gratuite (fichier .streamlit/secrets.toml).")

    best = catalog[catalog["n_ratings"] >= 100].sort_values("mean_rating", ascending=False).head(40)
    start = dt.date.today().toordinal() % len(best)               # la sélection change chaque jour
    picks = [best.iloc[(start + 7 * k) % len(best)] for k in range(5)]
    hero_carousel(picks)

    stats_html([("Films", len(catalog)), ("Utilisateurs", ratings["userId"].nunique()), ("Notes", len(ratings))])
    marquee(list(shelf(catalog, "populaires", 40)["display_title"]))

    section("Les plus populaires")
    film_grid(shelf(catalog, "populaires", 6), "pop", rank=True)
    section("Les mieux notés")
    film_grid(shelf(catalog, "mieux_notes", 6), "top", rank=True)
    section("Grands classiques")
    film_grid(shelf(catalog, "classiques", 6), "classic")

    section("Explorer par genre")
    genres = [g for g in all_genres(catalog) if g != "IMAX"]
    genre = st.pills("Genre", genres, default="Drama" if "Drama" in genres else genres[0], label_visibility="collapsed")
    film_grid(shelf(catalog, "genre", 6, genre or genres[0]), f"genre_{genre}")
    st.markdown('<div class="mr-foot">MOVIEREC · ENSA KHOURIBGA · DONNÉES MOVIELENS (GROUPLENS)</div>', unsafe_allow_html=True)

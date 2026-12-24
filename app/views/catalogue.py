"""Page catalogue : recherche, filtres, grille paginée."""
import streamlit as st

from app.catalog import SORT_OPTIONS, all_genres, paginate, search
from app.ui import film_grid, load_app_data, page_hero, topbar

PAGE_SIZE = 24


def render():
    topbar("catalogue")
    catalog, _ = load_app_data()
    years = catalog["year"].dropna()
    full = (int(years.min()), int(years.max()))
    defaults = {"c_text": "", "c_genres": [], "c_all": False, "c_years": full, "c_min": 0,
                "c_sort": list(SORT_OPTIONS)[0], "c_page": 1}
    for k, v in defaults.items():
        st.session_state.setdefault(k, v)

    def first_page():
        st.session_state["c_page"] = 1

    def reset():
        for k, v in defaults.items():
            st.session_state[k] = v

    page_hero("Le catalogue", "Explorer", f"{len(catalog):,} films".replace(",", " "),
              "Recherchez par titre, filtrez par genre, année ou popularité, puis ouvrez la fiche d'un film.",
              [(len(all_genres(catalog)), "genres"), (f"{full[0]} à {full[1]}", "années")])
    with st.container(key="filters_cat"):
        st.text_input("Rechercher un film", placeholder="Rechercher un titre : matrix, amélie, toy story…",
                      key="c_text", on_change=first_page, label_visibility="collapsed")
        a, b = st.columns([3, 1])
        genres = a.multiselect("Genres", all_genres(catalog), key="c_genres", placeholder="Tous les genres",
                               on_change=first_page, label_visibility="collapsed")
        sort = b.selectbox("Trier par", list(SORT_OPTIONS), key="c_sort", on_change=first_page, label_visibility="collapsed")
        with st.expander("Filtres avancés"):
            match_all = st.toggle("Le film doit avoir tous les genres choisis", key="c_all", disabled=len(genres) < 2,
                                  on_change=first_page)
            year_range = st.slider("Année de sortie", full[0], full[1], key="c_years", on_change=first_page)
            min_ratings = st.number_input("Nombre minimal de notes", 0, int(catalog["n_ratings"].max()), step=5,
                                          key="c_min", on_change=first_page)
            st.button("Réinitialiser les filtres", on_click=reset)

    result = search(catalog, st.session_state["c_text"], genres, match_all,
                    year_range if year_range != full else None, min_ratings, sort)
    if result.empty:
        st.info("Aucun film ne correspond à ces critères. Essayez d'élargir la recherche.")
        return

    _, pages = paginate(result, 1, PAGE_SIZE)
    st.session_state["c_page"] = min(st.session_state["c_page"], pages)
    p1, p2, p3 = st.columns([1, 3, 1])
    p1.button("Précédent", disabled=st.session_state["c_page"] <= 1,
              on_click=lambda: st.session_state.update(c_page=st.session_state["c_page"] - 1))
    p3.button("Suivant", disabled=st.session_state["c_page"] >= pages,
              on_click=lambda: st.session_state.update(c_page=st.session_state["c_page"] + 1))
    p2.markdown(f"<p style='text-align:center;margin-top:.4rem' class='mr-muted'><b>{len(result):,}</b> films · page "
                f"<b>{st.session_state['c_page']}</b> sur {pages}</p>".replace(",", " "), unsafe_allow_html=True)
    view, _ = paginate(result, st.session_state["c_page"], PAGE_SIZE)
    film_grid(view, "cat")

"""
MovieRec - Application Streamlit (J8).

Lancer depuis la racine du projet :   streamlit run app/main.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

st.set_page_config(page_title="MovieRec", layout="wide", initial_sidebar_state="collapsed")

from app.ui import inject_theme  # noqa: E402
from app.views import catalogue, home, profile, reco  # noqa: E402

inject_theme()

if not (ROOT / "data" / "processed" / "movies_clean.csv").exists():
    st.error("Les données sont introuvables dans `data/processed/`. "
             "Exécutez d'abord les notebooks 01 à 03 (voir le README).")
    st.stop()

import app.ui as ui  # noqa: E402

pages = [st.Page(home.render, title="Accueil", url_path="accueil", default=True),
         st.Page(catalogue.render, title="Catalogue", url_path="catalogue"),
         st.Page(profile.render, title="Mon profil", url_path="profil"),
         st.Page(reco.render, title="Recommandations", url_path="recommandations")]
ui.PAGES = pages                                  # la barre de navigation (ui.topbar) s'en sert
st.navigation(pages, position="hidden").run()

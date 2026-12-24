"""Test de bout en bout : l'application se lance et les pages répondent (nécessite les données)."""
import os
import sys
from pathlib import Path

import pytest
from app.profiles import ProfileStore

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

pytestmark = pytest.mark.skipif(not (ROOT / "data" / "processed" / "movies_clean.csv").exists(),
                                reason="données absentes")


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    monkeypatch.delenv("TMDB_API_KEY", raising=False)


def make_app():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    return AppTest.from_file(str(ROOT / "app" / "main.py"), default_timeout=90)


def test_home_page_runs():
    at = make_app().run()
    assert not at.exception
    assert any("--to:9742" in m.value for m in at.markdown)       # compteur animé : 9 742 films
    assert len(at.button) >= 24                       # 4 rayons de 6 films, un bouton chacun


def test_catalogue_search_filters_results():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    script = (f"import sys; sys.path.insert(0, {str(ROOT)!r})\n"
              "from app.ui import inject_theme\nfrom app.views import catalogue\n"
              "inject_theme(); catalogue.render()")
    at = AppTest.from_string(script, default_timeout=90).run()
    assert not at.exception
    at.text_input(key="c_text").set_value("matrix").run()
    assert not at.exception
    assert 4 <= len(at.button) <= 30
    at.text_input(key="c_text").set_value("zzzzqqq").run()
    assert not at.exception and any("Aucun film" in i.value for i in at.info)


def test_profile_page_creates_a_profile(tmp_path):
    from streamlit.testing.v1 import AppTest
    """La page « Mon profil » s'affiche et permet de créer un profil enregistré dans un fichier."""
    store_file = tmp_path / "profiles.json"
    src = f'''
import sys; sys.path.insert(0, r"{ROOT}")
import app.ui as ui, app.profiles as P
ui.default_path = lambda root: P.Path(r"{store_file}")
from app.ui import inject_theme
from app.views import profile
inject_theme(); profile.render()
'''
    at = AppTest.from_string(src, default_timeout=120).run()
    assert not at.exception
    at.text_input[0].set_value("Hiba")
    at.button[0].click()
    at.run()
    assert not at.exception
    assert [n for _, n in ProfileStore(store_file).list_profiles()] == ["Hiba"]


def test_reco_page_asks_for_a_profile():
    from streamlit.testing.v1 import AppTest
    src = f'''
import sys; sys.path.insert(0, r"{ROOT}")
from app.ui import inject_theme
from app.views import reco
inject_theme(); reco.render()
'''
    at = AppTest.from_string(src, default_timeout=120).run()
    assert not at.exception
    assert any("profil" in i.value.lower() for i in at.info)


def test_reco_page_shows_explanations_for_a_movielens_user():
    from streamlit.testing.v1 import AppTest
    if not (ROOT / "ontology" / "movierec.owl").exists():
        pytest.skip("ontologie absente")
    src = f'''
import sys; sys.path.insert(0, r"{ROOT}")
import streamlit as st
from app.ui import inject_theme
from app.views import reco
st.session_state["profile_ref"] = ("ml", 0)
inject_theme(); reco.render()
'''
    at = AppTest.from_string(src, default_timeout=180).run()
    assert not at.exception
    assert len(at.button) >= 10                                  # un bouton « Voir la fiche » par film
    assert any("rc-reason" in m.value for m in at.markdown)      # les raisons sont présentes dans les fenêtres « Pourquoi ? »
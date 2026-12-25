# MovieRec - image de l'application Streamlit (J12)
# Les données (data/) et la clé TMDb ne sont PAS dans l'image : elles sont fournies au lancement.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirements-app.txt .
RUN pip install -r requirements-app.txt

COPY app ./app
COPY ml ./ml
COPY ontology/movierec.owl ontology/fuzzy_config.json ontology/fuzzy_sets.py ./ontology/
COPY .streamlit/config.toml ./.streamlit/config.toml

# Utilisateur sans droits particuliers ; data/ est monté en volume (profils enregistrés dedans)
RUN useradd --create-home appuser && mkdir -p /app/data && chown -R appuser /app
USER appuser

EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8501/_stcore/health').status==200 else 1)"

CMD ["streamlit", "run", "app/main.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true"]

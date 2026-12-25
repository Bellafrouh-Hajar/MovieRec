# MovieRec - DevOps (J12)

Trois outils : **Docker** (lancer l'application partout), **GitHub Actions** (tests automatiques à chaque push),
**`ml/retrain.py`** (réentraîner les modèles et mettre à jour les recommandations).

## 1. Docker

L'image contient le code, l'ontologie et les bibliothèques. Elle ne contient **ni les données, ni la clé TMDb** :
`data/` est monté en volume au lancement (les profils créés dans l'application y sont enregistrés).
TensorFlow n'est pas nécessaire : les scores du réseau sont pré-calculés (`python -m ml.precompute_scores`).

Prérequis : Docker Desktop lancé, et le dossier `data/` prêt (notebooks 01 à 03, puis `python -m ml.precompute_scores`).

```
docker compose up --build
```
Ouvrir http://localhost:8501. Arrêter : `Ctrl + C`, puis `docker compose down`.

Affiches TMDb (facultatif) : créer un fichier `.env` à la racine contenant `TMDB_API_KEY=votre_cle` (jamais versionné).

Sans Compose :
```
docker build -t movierec .
docker run --rm -p 8501:8501 -v "${PWD}/data:/app/data" -e TMDB_API_KEY=votre_cle movierec
```

## 2. Tests automatiques (GitHub Actions)

Fichier : `.github/workflows/tests.yml`. À chaque push sur `main` et chaque Pull Request :
1. installation de Python 3.11 et de `requirements-dev.txt` (sans TensorFlow) ;
2. `python -m pytest tests -q -rs` ;
3. construction de l'image Docker.

Les données ne sont pas sur GitHub : les tests qui en ont besoin sont **ignorés** (marqués `skipped`).
Sans données, on obtient environ 70 réussis et 22 ignorés ; avec les données (sur un PC), 93+ réussis.
Le résultat s'affiche dans l'onglet **Actions** du dépôt et sur la Pull Request (croix rouge ou coche verte).

## 3. Réentraînement

```
python -m ml.retrain --dry-run                          # voir le plan sans rien faire
python -m ml.retrain                                    # 5 modèles, puis recalcul des scores
python -m ml.retrain --seeds 42 --epochs 2 --no-precompute   # essai rapide
```
Le script lit `ml/models/final_ranking_config.json`, entraîne sur train + val avec le même code que le notebook 08,
sauvegarde les anciens modèles dans `ml/models/backup_AAAAMMJJ_HHMMSS/`, remplace les modèles seulement si tout a
réussi, écrit `ml/models/retrain_log.json`, puis relance `ml.precompute_scores`.
`--include-test` ajoute aussi le jeu de test (déploiement final : les évaluations ne sont alors plus valables).
Durée : plusieurs minutes (5 modèles x 8 époques). Les dossiers `backup_*` ne doivent pas être versionnés.

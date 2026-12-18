# MovieRec

**Système hybride et explicable de recommandation de films** (projet multidisciplinaire 2026-2027, ENSA Khouribga).

MovieRec combine :

| Composante | Rôle |
|---|---|
| Deep Learning (TensorFlow / Keras) | Classer les films pour chaque utilisateur (Neural Collaborative Filtering avec genres et année) |
| Ontologie OWL (Protégé, owlready2, rdflib) | Représenter films, genres, utilisateurs et préférences de genre |
| Règles d'inférence et logique floue | Déduire les préférences (faible / moyenne / élevée) et expliquer les recommandations |
| Spark (PySpark) | Prétraitement et analyse des données |
| Streamlit | Interface web interactive (autorisée par l'encadrant en remplacement de la pile JavaScript) |
| Docker, GitHub Actions, MLflow | Déploiement, tests automatiques, suivi des modèles |

Dataset : [MovieLens Latest Small](https://grouplens.org/datasets/movielens/latest/) (GroupLens) : 610 utilisateurs, 9 742 films, 100 836 notes, 19 genres.

## Structure du dépôt

```text
MovieRec/
├── data/
│   ├── original/          # MovieLens brut (non versionné, voir scripts/download_data.py)
│   └── processed/         # Fichiers produits par les notebooks (non versionnés)
├── notebooks/
│   ├── 01_preprocessing.ipynb     # Nettoyage et préparation (PySpark)
│   ├── 02_eda.ipynb               # Analyse exploratoire
│   ├── 03_training_data.ipynb     # Découpage train / val / test, index, caractéristiques
│   ├── 04_model.ipynb             # Baselines et premier modèle NCF (notes)
│   ├── 05_evaluation.ipynb        # Précision, Recall, F1, NDCG@10
│   ├── 06_ranking_model.ipynb     # NCF de classement (échantillonnage négatif)
│   ├── 07_improved_model.ipynb    # Genres + année, 5 graines, bootstrap
│   └── 08_hybrid_explainable.ipynb  # Hybride réseau + ontologie, explications (J7)
├── scripts/
│   ├── download_data.py           # Télécharge MovieLens Latest Small
│   └── check_spark_env.py         # Vérifie Java et PySpark
├── ml/                    # Code partagé du modèle, de l'évaluation, de l'hybride et des explications
│   └── models/            # Modèles finaux (ncf_final_seed*.keras), configurations et résultats
├── ontology/              # Ontologie OWL, peuplement, ensembles flous, validation (voir ontology/README.md)
├── tests/                 # Tests automatiques (pytest)
├── docs/                  # PLANNING.md, figures
├── app/                   # Application Streamlit (à venir)
├── requirements.txt       # Dépendances
├── requirements-ml.txt    # Dépendances des étapes suivantes
└── environment.yml        # Environnement Conda
```

## Installation

Prérequis : **Java JDK 17 ou 21** (le projet est testé avec JDK 21), VS Code avec l'extension Jupyter, et un environnement Python
(Conda ou `.venv`, au choix).

**Option A : environnement virtuel `.venv` (PowerShell)**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt -r requirements-ml.txt
python -m ipykernel install --user --name movierec --display-name "movierec"
```

**Option B : Conda**

```bash
conda env create -f environment.yml
conda activate projet_multi
python -m ipykernel install --user --name projet_multi --display-name "projet_multi"
```

Si l'environnement existe déjà, il suffit de vérifier les dépendances avec
`pip install -r requirements.txt -r requirements-ml.txt`.

Vérification de Spark (nécessite les données, voir ci-dessous) :

```bash
python scripts/check_spark_env.py
```

## Données

Les données ne sont pas versionnées. Pour les récupérer :

```bash
python scripts/download_data.py
```

Elles sont placées dans `data/original/ml-latest-small/` (`movies.csv`, `ratings.csv`, `tags.csv`, `links.csv`).
Les notebooks ne modifient jamais ces fichiers.

## Exécution

1. Ouvrir le dossier du projet dans VS Code et choisir le kernel créé à l'installation.
2. Exécuter les notebooks dans l'ordre, `01` à `08` (Run All). Les notebooks 01 et 03 génèrent les fichiers de `data/processed/`
   (`movies_clean.csv`, `ratings_clean.csv`, `train.csv`, `val.csv`, `test.csv`, `mappings.json`, etc.).
3. Peupler et valider l'ontologie : suivre [ontology/README.md](ontology/README.md).
4. Lancer les tests : `python -m pytest tests -q`.

Les notebooks détectent automatiquement la racine du projet : ils fonctionnent lancés depuis la racine ou
depuis `notebooks/`.

## Résultats principaux (jeu de test)

NDCG@10 sur les utilisateurs ayant au moins un film pertinent (note ≥ 4) :

| Méthode | NDCG@10 |
|---|---|
| Popularité | 0,0464 |
| NCF de classement (train seul) | 0,0630 |
| NCF final (train + validation, 5 graines) | 0,0698 |
| Hybride réseau + ontologie (J7, train + validation) | 0,0714 |

Le gain du réseau sur la popularité est confirmé par bootstrap (2 000 tirages sur les utilisateurs). Le gain de l'hybride sur
le réseau seul est petit et non significatif : l'intérêt de l'hybride est surtout l'explicabilité. Le jeu de test a été consulté
plusieurs fois au cours du projet ; ce point est déclaré dans le rapport.

## Règles de travail (Git)

- Pas de poussée directe sur `main` : une branche par partie, puis une Pull Request.
- Ne jamais versionner `data/`, `.venv/`, `mlruns/`, `mlflow.db`, `.cache/`.
- Les modèles finaux `ml/models/ncf_final_seed*.keras` sont versionnés ; les essais `ncf_d*.keras` sont ignorés.

## Problèmes connus

- **Windows : écriture Spark.** L'écriture de fichiers locaux par Spark nécessite `winutils.exe` et `hadoop.dll`
  (variable `HADOOP_HOME`). Sans eux, le notebook 01 bascule automatiquement sur une écriture via pandas
  et l'indique dans son tableau de sauvegarde. Les fichiers produits sont identiques.
- **pandas 3.** PySpark 4.3 signale ne pas supporter pleinement pandas >= 3.0 (simple avertissement jusqu'ici).
  En cas de comportement étrange dans `toPandas()`, installer `pandas<3`.
- **Raisonneur HermiT** (ontologie) : demande Java ; la validation complète sur le gros fichier est lente, utiliser le fichier léger
  `ontology/movierec_light.owl` (voir `ontology/README.md`).
- **PowerShell et accents.** Ne pas réécrire des fichiers Markdown par commande PowerShell 5.1 (accents corrompus) : les éditer dans VS Code.

## Avancement

Voir [docs/PLANNING.md](docs/PLANNING.md).

## Licence des données et citation

Les données MovieLens sont fournies par GroupLens Research (Université du Minnesota) pour un usage de recherche ;
leur usage commercial et leur redistribution hors des conditions de la licence ne sont pas autorisés.
Voir le fichier `README.txt` fourni avec le dataset. En cas de publication ou de rapport, citer :

> F. Maxwell Harper and Joseph A. Konstan. 2015. *The MovieLens Datasets: History and Context.*
> ACM Transactions on Interactive Intelligent Systems 5(4), Article 19. https://doi.org/10.1145/2827872
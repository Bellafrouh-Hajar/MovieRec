# MovieRec

**Système hybride et explicable de recommandation de films** (projet multidisciplinaire 2026-2027, ENSA Khouribga).

MovieRec combine :

| Composante | Rôle |
|---|---|
| Deep Learning (TensorFlow / Keras) | Prédire la note qu'un utilisateur attribuerait à un film (embeddings, Neural Collaborative Filtering) |
| Ontologie OWL (Protégé, owlready2, rdflib) | Représenter films, genres, utilisateurs et préférences |
| Règles d'inférence et logique floue | Déduire les préférences et expliquer les recommandations |
| Spark (PySpark) | Prétraitement et analyse des données |
| Streamlit | Interface web interactive (autorisée par l'encadrant en remplacement de la pile JavaScript) |
| Docker, GitHub Actions, MLflow | Déploiement, tests automatiques, suivi des modèles |

Dataset : [MovieLens Latest Small](https://grouplens.org/datasets/movielens/latest/) (GroupLens).

## Structure du dépôt

```text
MovieRec/
├── data/
│   ├── original/          # MovieLens brut (non versionné, voir scripts/download_data.py)
│   └── processed/         # Fichiers produits par le notebook 01 (non versionnés)
├── notebooks/
│   ├── 01_preprocessing.ipynb   # Nettoyage et préparation (PySpark)
│   └── 02_eda.ipynb             # Analyse exploratoire
├── scripts/
│   ├── download_data.py         # Télécharge MovieLens Latest Small
│   └── check_spark_env.py       # Vérifie Java et PySpark
├── tests/                 # Tests automatiques (pytest)
├── docs/PLANNING.md       # Planning et état d'avancement
├── ml/                    # Modèle de recommandation (à venir)
├── ontology/              # Ontologie OWL (à venir)
├── app/                   # Application Streamlit (à venir)
├── requirements.txt       # Dépendances actuelles
├── requirements-ml.txt    # Dépendances des étapes suivantes
└── environment.yml        # Environnement Conda
```

## Installation

Prérequis : Anaconda (ou Miniconda), **Java JDK 17 ou 21** (le projet est testé avec JDK 21) et VS Code avec l'extension Jupyter.

```bash
conda env create -f environment.yml
conda activate projet_multi
python -m ipykernel install --user --name projet_multi --display-name "projet_multi"
```

Si l'environnement `projet_multi` existe déjà, il suffit de vérifier les dépendances avec
`pip install -r requirements.txt`.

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

1. Ouvrir le dossier `MovieRec` dans VS Code et choisir le kernel `projet_multi`.
2. Exécuter `notebooks/01_preprocessing.ipynb` (Run All) : génère cinq fichiers dans `data/processed/`
   (`movies_clean.csv`, `ratings_clean.csv`, `tags_clean.csv`, `interactions.csv`, `movies_genres.csv`).
3. Exécuter `notebooks/02_eda.ipynb` (Run All).
4. Lancer les tests : `pytest`.

Les notebooks détectent automatiquement la racine du projet : ils fonctionnent lancés depuis la racine ou
depuis `notebooks/`.

## Problèmes connus

- **Windows : écriture Spark.** L'écriture de fichiers locaux par Spark nécessite `winutils.exe` et `hadoop.dll`
  (variable `HADOOP_HOME`). Sans eux, le notebook 01 bascule automatiquement sur une écriture via pandas
  et l'indique dans son tableau de sauvegarde. Les fichiers produits sont identiques.
- **pandas 3.** PySpark 4.3 signale ne pas supporter pleinement pandas >= 3.0 (simple avertissement jusqu'ici).
  En cas de comportement étrange dans `toPandas()`, installer `pandas<3`.

## Avancement

Voir [docs/PLANNING.md](docs/PLANNING.md).

## Licence des données et citation

Les données MovieLens sont fournies par GroupLens Research (Université du Minnesota) pour un usage de recherche ;
leur usage commercial et leur redistribution hors des conditions de la licence ne sont pas autorisés.
Voir le fichier `README.txt` fourni avec le dataset. En cas de publication ou de rapport, citer :

> F. Maxwell Harper and Joseph A. Konstan. 2015. *The MovieLens Datasets: History and Context.*
> ACM Transactions on Interactive Intelligent Systems 5(4), Article 19. https://doi.org/10.1145/2827872

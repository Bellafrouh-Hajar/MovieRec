# Planning et état d'avancement

Légende : **Fait**, **En cours**, **A faire**.

## Semaine 1 : construire le système

| Jour | Objectif | Tâches | Statut |
|---|---|---|---|
| J1 | Préparation | Dataset, environnement, structure, dépôt GitHub, `.gitignore`, README, environnement | Fait (sous réserve de pousser ce dépôt sur GitHub) |
| J2 | Prétraitement | Nettoyage, genres, interactions, sauvegarde (PySpark) : `01_preprocessing.ipynb` | **Fait** |
| J3 | Analyse | EDA : `02_eda.ipynb` | **Fait** |
| J3 | Données d'entraînement | `03_training_data.ipynb` : mappings `userId`/`movieId` vers indices, découpage train/validation/test, genres multi-hot, année du film, profil utilisateur-genre, décision sur les réalisateurs | A faire |
| J4 | Deep Learning | Baseline non hybride, modèle embeddings/NCF (Keras), suivi MLflow | A faire |
| J5 | Évaluation | RMSE, MAE, Precision@K, Recall@K, NDCG@K ; comparaison hybride / non hybride ; sauvegarde du modèle | A faire |
| J6 | Ontologie | Protégé : Film, Genre, Utilisateur (et Réalisateur si enrichi), relations, exemples ; peuplement owlready2 | A faire |
| J7 | Explicabilité | Logique floue (intérêt faible / moyen / élevé par genre), règles, générateur d'explications, score hybride | A faire |

## Semaine 2 : construire l'application

| Jour | Objectif | Tâches | Statut |
|---|---|---|---|
| J8 | Interface | Application Streamlit, catalogue, recherche, filtre par genre | A faire |
| J9 | Préférences | Notation des films, stockage du profil, questionnaire de démarrage | A faire |
| J10 | Recommandations | Connexion du modèle, nouvel utilisateur, top-K sans films déjà notés | A faire |
| J11 | Explications | Règles et ontologie combinées au score du modèle, affichage des critères | A faire |
| J12 | DevOps / MLOps | Dockerfile, Docker Compose, GitHub Actions, script de réentraînement, surveillance | A faire |
| J13 | Tests | Tests unitaires et d'intégration, correction des bugs, captures d'écran | A faire |
| J14 | Finalisation | Rapport technique, guide utilisateur, diapositives, démonstration | A faire |

## Points de décision ouverts

- **Réalisateurs :** MovieLens ne contient pas cette information. Enrichir via `links.csv` (identifiants IMDb / TMDb)
  ou renoncer à la relation « réalisé par » et le justifier dans le rapport. A trancher avant J6.
- **Découpage des données :** aléatoire ou temporel (l'EDA montre une activité répartie sur plusieurs années). A trancher au J3.
- **Volume de données :** le cahier des charges parle de données massives ; le projet utilise MovieLens Latest Small.
  Justification à rédiger dans le rapport (pipeline paramétrable, exécution de démonstration sur un jeu plus grand possible).

# MovieRec — Bilan détaillé de la partie « données et modèle » (J1 à J5)

> Document de travail destiné à servir de base au rapport technique.
> Il décrit **ce qui a été fait, pourquoi, avec quels résultats et quelles limites**.
> Les chiffres proviennent des notebooks exécutés sur votre machine (01 à 07). Ceux du notebook 07 sont ceux de votre exécution complète (5 graines). Tout chiffre peut varier légèrement d'une exécution à l'autre (voir section 12).

---

## 1. Contexte et objectifs

**MovieRec** est un système de recommandation de films **hybride** et **explicable**. Il combine :

| Composante | Rôle | État |
|---|---|---|
| Deep Learning (TensorFlow/Keras) | Prédire une note et classer les films à recommander | **Fait (J4 à J7 du modèle)** |
| Ontologie OWL (Protégé, owlready2) | Représenter films, genres, utilisateurs, préférences | À faire (J6 du planning) |
| Règles d'inférence et logique floue | Déduire les préférences, générer les explications | À faire (J7 du planning) |
| Spark (PySpark) | Prétraitement et analyse des données | **Fait** |
| Streamlit | Interface web | À faire (semaine 2) |
| Docker, GitHub Actions, MLflow | Déploiement, tests, suivi des modèles | MLflow fait ; reste à faire |

**Périmètre de ce document :** données, analyse exploratoire, préparation, baselines, modèles de Deep Learning et leur évaluation.

**Correspondance avec le planning :**

| Jour | Contenu | État |
|---|---|---|
| J1 | Base du dépôt, environnement | Fait (réserve : poussée sur GitHub à confirmer) |
| J2 | Prétraitement | Fait (notebook 01) |
| J3 | EDA et données d'entraînement | Fait (notebooks 02 et 03) |
| J4 | Baselines et modèle Deep Learning, suivi MLflow | Fait (notebook 04) |
| J5 | Évaluation (RMSE, MAE, Precision, Recall, F1, NDCG) | Fait (notebooks 05, 06 et 07) |

---

## 2. Environnement technique

| Élément | Version / choix |
|---|---|
| Système | Windows, projet et caches sur le disque `D:` |
| Python | 3.12.10, environnement virtuel `.venv` |
| PySpark | 4.3.0 (Java JDK 17 Temurin) |
| TensorFlow | `tensorflow-cpu` 2.22.0 (CPU uniquement) |
| Keras | 3.16.0 |
| MLflow | 3.18.2, suivi dans une base SQLite (`mlflow.db`) |
| pandas / NumPy | pandas 2.3.3 (`pandas<3` imposé par la compatibilité PySpark), NumPy 2.5.5 |
| Autres | scikit-learn, matplotlib, seaborn, Streamlit 1.68.0, RDFLib 7.6.0, Owlready2 0.51, Jupyter |
| Éditeur | VS Code avec notebooks Jupyter |

> **À signaler dans le rapport :** le README mentionne un environnement Conda (`projet_multi`), alors que le travail a été fait avec un environnement `.venv`. Mettre le README à jour.

---

## 3. Les données : MovieLens Latest Small

Source : GroupLens, jeu de données **MovieLens Latest Small**.

| Fichier brut | Contenu |
|---|---|
| `movies.csv` | `movieId`, `title` (avec l'année entre parenthèses), `genres` (séparés par `\|`) |
| `ratings.csv` | `userId`, `movieId`, `rating` (0,5 à 5 par pas de 0,5), `timestamp` |
| `tags.csv` | `userId`, `movieId`, `tag` (texte libre), `timestamp` |

**Volumétrie :**

| Indicateur | Valeur |
|---|---|
| Films du catalogue | 9 742 |
| Films ayant au moins une note | 9 724 (18 films jamais notés) |
| Utilisateurs | 610 |
| Notes | 100 836 |
| Tags | 3 683 (1 589 distincts) |
| Genres distincts | 19 |
| Densité de la matrice utilisateur–film | 1,7 % |
| Période couverte | du 29/03/1996 au 24/09/2018 |

---

## 4. Prétraitement (notebook `01_preprocessing.ipynb`, PySpark)

### 4.1 Démarche
Principe directeur : **ne supprimer que ce qui est justifié et tracer chaque suppression** (journal de nettoyage).

| Étape | Contrôle / action | Résultat |
|---|---|---|
| Chargement | Lecture CSV avec PySpark, `inferSchema` puis conversion explicite des types | Schéma déterministe |
| Espaces | Suppression des espaces inutiles (début/fin, multiples, autour de `\|`) | Contenu non modifié autrement |
| Valeurs manquantes | Chaînes vides converties en `null` ; genre manquant remplacé par `(no genres listed)` | 0 genre manquant |
| Doublons | Doublons exacts et doublons de clé (`userId`, `movieId`) recherchés | Aucune suppression nécessaire |
| Validité des notes | Intervalle [0,5 ; 5], pas de 0,5 | Valeurs : 0,5, 1,0, … 5,0 (conformes) |
| Identifiants | Positifs, intégrité référentielle (chaque film noté existe dans le catalogue) | Aucune incohérence |
| Bilan | Comparaison avant/après | **Aucune ligne supprimée** : données déjà de bonne qualité |

### 4.2 Traitement des genres
- La colonne `genres` est une chaîne (`Action|Adventure|Sci-Fi`), inutilisable directement.
- Elle est transformée en liste, puis « éclatée » en table longue (`movies_genres.csv`, 22 050 lignes).
- **19 genres uniques.** Le pseudo-genre `(no genres listed)` est traité à part (34 films sans genre).
- Nombre de genres par film : 1 genre pour 2 817 films, 2 pour 3 218, 3 pour 2 338, jusqu'à 10 pour un film.

### 4.3 Préparation pour le modèle
- Table `interactions` (`userId`, `movieId`, `rating`) : 100 836 lignes, une note par couple.
- Statistiques par utilisateur et par film (nombre de notes, moyenne). **Attention fuite de données :** ces statistiques sont calculées sur toutes les notes ; elles servent à comprendre les données, pas à entraîner.

### 4.4 Fichiers produits (`data/processed/`)
`movies_clean.csv`, `ratings_clean.csv`, `tags_clean.csv`, `interactions.csv`, `movies_genres.csv`.

### 4.5 Difficulté rencontrée
Sous Windows, l'écriture CSV par Spark échoue (composants Hadoop natifs absents). Le notebook bascule automatiquement sur une **écriture de repli avec pandas**, ce qui produit un vrai fichier unique. La lecture et la vérification de la sauvegarde sont ensuite réussies.

---

## 5. Analyse exploratoire (notebook `02_eda.ipynb`)

### 5.1 Notes
| Indicateur | Valeur |
|---|---|
| Moyenne | 3,502 |
| Médiane | 3,5 |
| Note la plus fréquente | 4,0 |
| Écart-type | 1,043 |
| Asymétrie | −0,637 (majorité de notes élevées) |

> **Point clé :** prédire toujours la moyenne donne un RMSE ≈ écart-type ≈ 1,04. C'est la barre minimale que le modèle doit battre.

### 5.2 Évolution temporelle
- Année la plus active : 2000 (10 % de toutes les évaluations).
- Note moyenne annuelle entre 3,31 et 3,88.
- **Conséquence :** les goûts et l'activité évoluent, d'où le choix d'un découpage **temporel** (section 6).

### 5.3 Utilisateurs
| Indicateur | Valeur |
|---|---|
| Notes moyennes par utilisateur | 165,3 |
| Minimum de notes par utilisateur | 20 |
| Utilisateurs avec moins de 30 notes | 109 (17,9 %) |
| Part des notes produites par les 10 % d'utilisateurs les plus actifs | 47,7 % |

### 5.4 Films
| Indicateur | Valeur |
|---|---|
| Notes moyennes par film noté | 10,37 |
| Médiane de notes par film | 3 |
| Films notés moins de 5 fois | 6 074 (62,5 % des films notés) |
| Corrélation de Spearman popularité / note moyenne | 0,040 (tous les films) contre 0,311 (films avec au moins 50 notes, soit 450 films) |

> **Lecture :** les moyennes calculées sur très peu de notes sont instables et masquent la relation entre popularité et qualité. D'où l'usage de moyennes **lissées** dans les baselines.

### 5.5 Genres
- 19 genres, très inégalement représentés (Drama 4 361 films, Comedy 3 756, Thriller 1 894, Action 1 828…).
- 6 891 films (70,7 %) ont au moins 2 genres.
- Un genre très fréquent est peu discriminant pour expliquer une recommandation.

### 5.6 Tags
- 3 683 tags, 1 589 distincts (1 475 après passage en minuscules).
- Seulement 1 572 films (16,1 %) et 58 utilisateurs (9,5 %) ont posé un tag : **information partielle**.
- Vocabulaire libre et bruité (ex. `in netflix queue`, 131 utilisations, simple liste personnelle).

### 5.7 Implications pour le modèle (formulées par l'EDA)
1. Identifiants non contigus : prévoir un **mapping vers des indices** pour les couches Embedding.
2. Matrice très creuse (1,7 %) : l'absence de note n'est **pas** une note de zéro.
3. Démarrage à froid (utilisateurs ou films avec peu de notes) : prévoir un repli et un apport du contenu (genres).
4. Découpage temporel recommandé pour éviter une évaluation trop optimiste.

---

## 6. Préparation des données d'entraînement (notebook `03_training_data.ipynb`)

### 6.1 Mappings
- `userId` et `movieId` convertis en indices de 0 à N−1 : **610 utilisateurs** et **9 742 films** (tous les films du catalogue, même sans note).
- Sauvegardés dans `mappings.json` (avec la liste des 19 genres) pour les réutiliser dans l'application.

### 6.2 Découpage temporel par utilisateur (80 / 10 / 10)
Pour chaque utilisateur, notes triées par date : les 80 % les plus anciennes pour l'entraînement, les 10 % suivantes pour la validation, les 10 % les plus récentes pour le test.

| Ensemble | Notes | Utilisateurs | Notes sur des films absents du train |
|---|---|---|---|
| Train | 80 896 | 610 | 0 % |
| Validation | 10 122 | 610 | 7,4 % |
| Test | 9 818 | 610 | 9,5 % |

**Justification :** simule la situation réelle (prédire le futur à partir du passé) et évite qu'un modèle « voie » des notes plus récentes que celles qu'il doit prédire.
**Limite :** le découpage est temporel *par utilisateur*, pas à une date unique pour tous.

### 6.3 Caractéristiques des films (`movie_features.csv`)
- Genres encodés en **multi-hot** (19 colonnes).
- **Année** extraite du titre par expression régulière ; 13 films sans année (indicateur `year_missing`, médiane utilisée puis normalisation min-max → `year_norm`).
- Au total **21 caractéristiques** par film.

### 6.4 Profil utilisateur–genre (`user_genre_profile.csv`)
Calculé sur le **train uniquement** (pas de fuite). Pour chaque couple (utilisateur, genre) :

| Colonne | Signification |
|---|---|
| `n_ratings` | Nombre de films notés dans ce genre |
| `mean_rating` | Note moyenne dans ce genre |
| `frequency` | Part des films notés par l'utilisateur qui ont ce genre |
| `relative_rating` | Écart entre la note moyenne du genre et la moyenne de l'utilisateur |

Ce profil servira à la **logique floue** et aux **explications** (faible / moyen / élevé par genre).

### 6.5 Décision sur les réalisateurs
MovieLens Latest Small ne contient pas les réalisateurs. **Décision proposée :** ne pas enrichir les données et ne pas modéliser la relation « réalisé par ». À **confirmer avec le cahier des charges et l'encadrant.**

### 6.6 Fichiers produits
`train.csv`, `val.csv`, `test.csv`, `movie_features.csv`, `user_genre_profile.csv`, `mappings.json`.

---

## 7. Méthodologie d'évaluation

### 7.1 Deux questions, deux familles de métriques

**A. Prédire une note (régression)** — mesurée sur les notes du jeu évalué :

- **RMSE** = racine de la moyenne des carrés des erreurs. Pénalise davantage les grosses erreurs. Plus bas = meilleur.
- **MAE** = moyenne des erreurs en valeur absolue. Plus bas = meilleur.
- Les prédictions sont bornées à [0,5 ; 5] avant le calcul.

**B. Recommander une liste de films (classement), avec K = 10 :**

- Un film est **pertinent** pour un utilisateur s'il l'a noté **4 ou plus** dans le jeu évalué.
- **Candidats :** les films présents dans le train, **hors films déjà vus** par l'utilisateur (train et validation).
- Seuls les utilisateurs ayant au moins un film pertinent sont évalués (559 utilisateurs sur 610 pour le test).

| Métrique | Définition (calculée par utilisateur puis moyennée) |
|---|---|
| **Precision@10** | Part des 10 films proposés qui sont pertinents |
| **Recall@10** | Part des films pertinents de l'utilisateur retrouvés dans les 10 |
| **F1@10** | Moyenne harmonique de la précision et du rappel |
| **NDCG@10** | Qualité de l'ordre : un film pertinent compte plus s'il est placé haut (pondération 1/log₂(rang+1)), normalisé entre 0 et 1 |

### 7.2 Règles de rigueur appliquées
1. Les réglages (architecture, nombre d'époques, poids α) sont choisis **uniquement sur la validation**.
2. Le **test** n'est utilisé qu'à la fin.
3. Le profil utilisateur–genre, la popularité et les biais sont calculés **sur le train uniquement** (sauf pour le modèle final, section 11).
4. Graine aléatoire fixée (42, puis 42 à 46 pour la moyenne de modèles).
5. Chaque expérience est enregistrée dans **MLflow**.

---

## 8. Baselines non hybrides (notebook `04_model.ipynb`)

Elles servent de **points de comparaison** : un modèle complexe n'a d'intérêt que s'il les bat.

| Baseline | Principe |
|---|---|
| Moyenne globale | Toujours prédire la moyenne du train (3,5) |
| Moyenne par film | Moyenne des notes du film, **lissée** vers la moyenne globale (force du lissage : 10 notes fictives) |
| Biais utilisateur + film | Note = moyenne globale + biais du film + biais de l'utilisateur (lissés, force 10) |
| Popularité | Classer les films par nombre de notes dans le train (pour le classement uniquement) |

---

## 9. Modèle de Deep Learning pour prédire les notes (NCF, notebook 04)

### 9.1 Architecture
Neural Collaborative Filtering avec Keras :

1. Une **embedding** par utilisateur et par film (dimension `d`).
2. Un **biais** appris par utilisateur et par film.
3. Les vecteurs utilisateur et film et leur produit sont concaténés, puis passent dans :
   Dense 64 (ReLU) → Dropout → Dense 32 (ReLU) → Dense 1.
4. **Note prédite = moyenne globale + biais utilisateur + biais film + sortie du réseau.**
   Cette forme « résiduelle » part des baselines et laisse le réseau apprendre ce qu'elles ne capturent pas.

### 9.2 Entraînement
| Paramètre | Valeur |
|---|---|
| Perte | Erreur quadratique moyenne (MSE) |
| Optimiseur | Adam, taux d'apprentissage 0,001 |
| Taille de lot | 512 |
| Époques maximum | 30, **arrêt anticipé** (patience 3, restauration des meilleurs poids) |
| Régularisation | L2 sur les embeddings, Dropout |
| Films absents du train | **Repli** sur « moyenne globale + biais utilisateur » (le réseau n'a rien appris sur eux) |

### 9.3 Trois configurations testées (validation)

| Configuration | Dimension | L2 | Dropout | RMSE | MAE |
|---|---|---|---|---|---|
| **A (retenue)** | 16 | 1e-5 | 0,3 | **0,8864** | **0,6770** |
| B | 32 | 1e-5 | 0,5 | 0,8865 | 0,6778 |
| C | 16 | 5e-5 | 0,5 | 0,8878 | 0,6785 |

Les trois sont pratiquement équivalentes. La meilleure est enregistrée sous `ml/models/ncf_best.keras`.

### 9.4 Résultats de prédiction de note

| Modèle | RMSE validation | RMSE test | MAE test |
|---|---|---|---|
| Moyenne globale | 1,062 | 1,076 | 0,846 |
| Moyenne par film | 1,001 | 1,010 | 0,786 |
| Biais utilisateur + film | 0,897 | 0,908 | 0,705 |
| **NCF (notes)** | **0,886** | **0,902** | **0,691** |

**Lecture :**
- L'erreur moyenne est d'environ **0,9 étoile**, résultat correct pour MovieLens Small avec un test décalé dans le temps.
- Le NCF est le meilleur, mais il gagne seulement environ **0,7 % de RMSE** (et 2 % de MAE) sur la baseline des biais : la plus grande partie du signal est déjà dans les biais utilisateur et film.

---

## 10. Évaluation du classement et découverte du problème (notebook `05_evaluation.ipynb`)

Résultats sur le **test** (559 utilisateurs évalués, K = 10) :

| Modèle | Precision@10 | Recall@10 | F1@10 | NDCG@10 |
|---|---|---|---|---|
| Popularité | 0,0267 | 0,0473 | 0,0260 | 0,0464 |
| Biais utilisateur + film | 0,0209 | 0,0364 | 0,0199 | 0,0346 |
| NCF (notes) | 0,0082 | 0,0159 | 0,0080 | 0,0179 |

### Constat important
**Le NCF entraîné pour prédire des notes est le meilleur sur le RMSE mais le moins bon pour recommander.**
Explication : il a appris *quelle note* un utilisateur donnerait à un film qu'il a vu, pas *quels films* l'utilisateur choisit de voir. Or recommander revient à classer des films que l'utilisateur n'a pas encore vus.

> Conséquence de conception : il faut **deux modèles** aux rôles différents — un pour la **note**, un pour le **classement**. Cette observation, issue du test, a motivé le notebook 06 (voir la limite correspondante en section 13).

---

## 11. Modèles de classement

### 11.1 NCF de classement avec échantillonnage de négatifs (notebook `06_ranking_model.ipynb`)

**Principe (retour implicite) :**
- **Positif :** tout film noté par l'utilisateur dans le train.
- **Négatifs :** 4 films non notés tirés au hasard par positif, **retirés à chaque époque**.
- Le réseau apprend à distinguer « film choisi » et « film non choisi » (perte d'entropie croisée binaire, sortie = score de classement).

**Réglages :** dimension 32, Dropout 0,2, L2 testé à 1e-6 et 1e-5, lot de 1 024, évaluation sur la validation toutes les 2 époques.

**Choix sur la validation :** meilleure configuration `d = 32, L2 = 1e-5`, **époque 6**. Le NDCG de validation monte à l'époque 6 (≈ 0,061) puis retombe vers 0,049 à l'époque 10 : fort sur-apprentissage, d'où l'importance de l'arrêt au bon moment.

**Combinaison avec la popularité :** score = α × rang du NCF + (1 − α) × popularité, avec α choisi sur la validation (α = 0,95).

| Modèle | Precision@10 | Recall@10 | F1@10 | NDCG@10 |
|---|---|---|---|---|
| *Validation* — Popularité | 0,0338 | 0,0593 | 0,0344 | 0,0552 |
| *Validation* — NCF classement | 0,0373 | 0,0645 | 0,0381 | 0,0612 |
| *Validation* — Combinaison | 0,0375 | 0,0644 | 0,0382 | 0,0617 |
| *Test* — Popularité | 0,0267 | 0,0473 | 0,0260 | 0,0464 |
| *Test* — NCF classement | 0,0288 | 0,0544 | 0,0288 | 0,0490 |
| *Test* — Combinaison | 0,0297 | 0,0570 | 0,0294 | 0,0517 |

**Lecture :** le NCF de classement dépasse la popularité, mais le gain est faible et non démontré statistiquement à ce stade.

### 11.2 Modèle de classement amélioré (notebook `07_improved_model.ipynb`)

**Trois améliorations :**

1. **Genres et année** ajoutés au modèle : les 21 caractéristiques du film passent par une couche dense et s'ajoutent à l'embedding du film et à son biais. Cela aide surtout les films peu notés.
2. **Moyenne de 5 entraînements** (graines 42 à 46) : réduit l'instabilité d'un entraînement unique.
3. **Réentraînement final sur train + validation** avec les mêmes réglages (8 époques, α choisi) : plus de notes, plus récentes.

**Étape A — Les genres et l'année aident-ils ?** (graine 42, NDCG@10 de validation)

| Époque | Sans genres/année | Avec genres/année |
|---|---|---|
| 2 | 0,0463 | 0,0440 |
| 4 | 0,0503 | **0,0537** |
| 6 | 0,0594 | **0,0657** |
| 8 | 0,0576 | **0,0693** |
| 10 | 0,0493 | **0,0653** |

Meilleur point : 0,0594 (sans) contre **0,0693 (avec)**, soit environ **+17 %**. La version avec genres est meilleure à presque toutes les époques : **retenue, 8 époques**.

**Étape B — Moyenne de plusieurs modèles** (validation)

| Modèle | Precision@10 | Recall@10 | F1@10 | NDCG@10 |
|---|---|---|---|---|
| Popularité | 0,0338 | 0,0593 | 0,0344 | 0,0552 |
| 1 modèle | 0,0409 | 0,0766 | 0,0426 | 0,0693 |
| **Moyenne de 5 modèles** | **0,0464** | **0,0815** | **0,0475** | **0,0737** |
| Moyenne + popularité | 0,0464 | 0,0815 | 0,0475 | 0,0737 |

- NDCG de validation par graine : 0,0693 / 0,0693 / 0,0626 / 0,0673 / 0,0658 (l'écart entre graines justifie la moyenne).
- **α = 1,0** : la popularité n'apporte plus rien, le NCF amélioré est utilisé seul.

**Étape C — Test final** (559 utilisateurs)

| Modèle | Precision@10 | Recall@10 | F1@10 | NDCG@10 |
|---|---|---|---|---|
| Popularité (train) | 0,0267 | 0,0473 | 0,0260 | 0,0464 |
| NCF amélioré, train seul | 0,0381 | 0,0729 | 0,0394 | 0,0630 |
| Popularité (train + val) | 0,0268 | 0,0473 | 0,0260 | 0,0466 |
| **NCF amélioré, train + val** | **0,0417** | **0,0765** | **0,0417** | **0,0698** |

**Étape D — L'écart avec la popularité est-il fiable ?** Test par **bootstrap** (2 000 tirages d'utilisateurs avec remise), intervalle de confiance à 95 % de la différence moyenne :

| Version | Métrique | Différence | IC 95 % | Écart fiable ? |
|---|---|---|---|---|
| Train seul | Precision@10 | +0,0114 | [0,0063 ; 0,0163] | Oui |
| Train seul | NDCG@10 | +0,0166 | [0,0067 ; 0,0266] | Oui |
| Train + val | Precision@10 | +0,0148 | [0,0095 ; 0,0206] | Oui |
| Train + val | NDCG@10 | +0,0232 | [0,0140 ; 0,0333] | Oui |

**Conclusion :** le modèle final est **réellement meilleur que la popularité** (environ **+55 % en précision et +50 % en NDCG**), les intervalles excluant 0.

### 11.3 Modèles livrés
| Fichier | Rôle |
|---|---|
| `ml/models/ncf_best.keras` | Prédire la **note** d'un film |
| `ml/models/ncf_final_seed42…46.keras` | Les 5 modèles de **classement** (à moyenner) |
| `ml/models/final_ranking_config.json` | α, nombre d'époques, graines, liste des caractéristiques |
| `ml/models/*.csv` | Tableaux de résultats de validation et de test |

---

## 12. Tableau de synthèse

### 12.1 Prédiction de note (test)
| Modèle | RMSE | MAE |
|---|---|---|
| Moyenne globale | 1,076 | 0,846 |
| Moyenne par film | 1,010 | 0,786 |
| Biais utilisateur + film | 0,908 | 0,705 |
| **NCF (notes)** | **0,902** | **0,691** |

### 12.2 Recommandation, top 10 (test)
| Modèle | Precision@10 | Recall@10 | F1@10 | NDCG@10 |
|---|---|---|---|---|
| NCF (notes) | 0,008 | 0,016 | 0,008 | 0,018 |
| Biais utilisateur + film | 0,021 | 0,036 | 0,020 | 0,035 |
| Popularité | 0,027 | 0,047 | 0,026 | 0,046 |
| NCF classement (06) | 0,029 | 0,054 | 0,029 | 0,049 |
| NCF classement + popularité (06) | 0,030 | 0,057 | 0,029 | 0,052 |
| NCF amélioré, train seul (07) | 0,038 | 0,073 | 0,039 | 0,063 |
| **NCF amélioré, train + val (07)** | **0,042** | **0,077** | **0,042** | **0,070** |

**Évolution du NDCG@10 de test :** 0,018 (NCF de notes) → 0,046 (popularité) → 0,049 (06) → 0,052 (06 + popularité) → 0,063 (07, train seul) → **0,070 (07, final)**.

### 12.3 Comment interpréter la qualité
- Une Precision@10 d'environ 0,04 signifie qu'en moyenne **environ 0,4 film pertinent sur 10 proposés**. Cela paraît faible mais il faut retrouver quelques films parmi plus de 9 000, avec un test décalé dans le temps et sur une petite base.
- Le point important n'est pas la valeur absolue mais la **comparaison honnête** à des méthodes simples, avec un écart **statistiquement fiable**.

---

## 13. Analyse critique et limites

| Limite | Détail |
|---|---|
| **Test consulté plusieurs fois** | Notebooks 05, 06 et 07. Le choix de créer un modèle de classement (06) a été motivé par les résultats du test du 05. Les réglages internes restent faits sur la validation, mais il faut le déclarer. |
| **Sélection optimiste sur la validation** | Le meilleur point est choisi parmi plusieurs évaluations : le score de validation est un peu surestimé (0,074 en validation contre 0,063 en test pour le train seul). |
| **Films absents du train** | 7,4 % (validation) et 9,5 % (test) des notes portent sur des films jamais vus à l'entraînement. Ils ne sont pas candidats : le rappel ne peut pas atteindre 100 %. |
| **Petite base** | 610 utilisateurs, 62,5 % des films notés moins de 5 fois : peu de signal pour les films rares. |
| **Découpage temporel par utilisateur** | Pas une date de coupure unique pour tous. |
| **Gain du réentraînement** | Le passage de 0,063 à 0,070 en NDCG vient en partie de notes plus récentes, ce qui n'est pas exactement une « amélioration du modèle » mais de l'usage de plus de données. |
| **Variabilité** | Les chiffres varient légèrement entre exécutions et machines (graines, calcul parallèle). D'où la moyenne de 5 modèles et l'intervalle de confiance. |
| **Retour implicite** | Tout film noté est traité comme un positif, même noté 1 étoile. Un film non noté n'est pas forcément « non aimé » (négatifs échantillonnés au hasard). |
| **Réalisateurs, tags** | Non utilisés dans les modèles (tags très partiels, réalisateurs absents). |

---

## 14. Choix de conception et justifications

| Choix | Justification |
|---|---|
| PySpark pour le prétraitement | Exigence du cahier des charges ; pipeline reproductible |
| Streamlit | Autorisé par l'encadrant, garde tout le projet en Python |
| Découpage temporel | Reproduit l'usage réel (passé → futur) |
| Moyennes lissées | Évitent des moyennes instables sur peu de notes |
| Baselines non hybrides | Exigence du cahier des charges et point de comparaison honnête |
| Forme résiduelle (moyenne + biais + réseau) | Part des baselines, le réseau n'apprend que le reste |
| Deux modèles (note et classement) | Mesure empirique : le modèle de notes classe mal |
| Échantillonnage de négatifs | Apprend à classer des films non vus |
| Genres et année dans le NCF | Aident les films rares ; relie le modèle à l'ontologie |
| Moyenne de 5 graines | Réduit la variance d'un entraînement |
| Bootstrap sur les utilisateurs | Vérifie que l'écart avec la popularité n'est pas dû au hasard |
| MLflow (SQLite) | Traçabilité des expériences, exigence du cahier |
| Profil utilisateur–genre sur le train | Pas de fuite ; base de la logique floue |

---

## 15. Problèmes rencontrés et solutions

| Problème | Solution |
|---|---|
| Téléchargement de PySpark (456 Mo) interrompu plusieurs fois | Téléchargement avec `curl.exe` (reprise automatique), puis installation depuis le fichier local |
| Disque `C:` presque plein (0,16 Go libre) | Redirection de `TEMP`, `TMP`, du cache pip, de IPython, de Keras et de Spark vers `D:\MovieRec\.cache` ; suppression de l'archive après installation |
| Écriture CSV de Spark impossible sous Windows | Repli automatique sur pandas dans le notebook 01 |
| Incompatibilité PySpark avec pandas 3 | Installation de `pandas<3` |
| Premier import de TensorFlow très lent | Normal au premier lancement ; les messages `oneDNN` sont informatifs |
| Message « database or disk is full » dans le kernel | Concerne seulement l'historique des commandes IPython ; lié au disque `C:` |
| Avertissement de `retracing` Keras (notebook 04) | Sans conséquence sur les résultats |

---

## 16. Artefacts produits

```text
MovieRec/
├── data/processed/
│   ├── movies_clean.csv, ratings_clean.csv, tags_clean.csv     # notebook 01
│   ├── interactions.csv, movies_genres.csv                      # notebook 01
│   ├── train.csv, val.csv, test.csv                             # notebook 03
│   ├── movie_features.csv, user_genre_profile.csv               # notebook 03
│   └── mappings.json                                            # notebook 03
├── notebooks/
│   ├── 01_preprocessing.ipynb        # nettoyage, genres, interactions (PySpark)
│   ├── 02_eda.ipynb                  # analyse exploratoire
│   ├── 03_training_data.ipynb        # mappings, découpage, caractéristiques, profil
│   ├── 04_model.ipynb                # baselines et NCF de notes (MLflow)
│   ├── 05_evaluation.ipynb           # évaluation finale RMSE/MAE + classement
│   ├── 06_ranking_model.ipynb        # NCF de classement (négatifs)
│   └── 07_improved_model.ipynb       # genres, 5 graines, train + val, bootstrap
├── ml/models/
│   ├── ncf_best.keras, popularity.csv, validation_results.csv, test_results.csv
│   ├── ncf_ranking.keras, ranking_test_results.csv, ranking_config.json
│   ├── ncf_final_seed42…46.keras, ranking_test_results_v2.csv
│   └── final_ranking_config.json
├── mlflow.db                          # suivi des expériences
└── tests/test_data_integrity.py       # 8 tests d'intégrité des données (réussis)
```

**À ne pas pousser sur GitHub :** `data/`, `.cache/`, `mlflow.db`, `mlruns/`, `ml/models/` (ajouter au `.gitignore`).

---

## 17. Suggestion de plan pour le rapport technique

1. **Introduction** : problème, objectifs, composantes (section 1).
2. **Données** : MovieLens, volumétrie (section 3).
3. **Prétraitement** et **analyse exploratoire** : sections 4 et 5, avec les figures des notebooks (distribution des notes, activité des utilisateurs, long tail des films, genres, sparsité).
4. **Préparation des données** : mappings, découpage temporel, caractéristiques, profil utilisateur–genre (section 6).
5. **Méthodologie d'évaluation** : section 7 (définitions des métriques, protocole).
6. **Modèles** : baselines, NCF de notes, NCF de classement, NCF amélioré (sections 8 à 11).
7. **Résultats et discussion** : synthèse (section 12), limites (section 13).
8. **Suivi des expériences (MLflow)** : captures de l'interface comparant les essais.
9. **Choix techniques et difficultés** : sections 14 et 15.
10. **Suite** : ontologie, logique floue, hybride, application, DevOps (section 18).

**Figures et captures à prévoir :** distribution des notes, nombre de notes par utilisateur et par film (échelle logarithmique), genres, évolution temporelle, courbes de validation (NDCG par époque), tableau MLflow, schéma de l'architecture NCF.

---

## 18. Suite du projet

| Jour | Tâche |
|---|---|
| J6 | Ontologie (Protégé : Film, Genre, Utilisateur ; peuplement avec owlready2) |
| J7 | Logique floue, règles, explications, **score hybride** (comparer l'hybride à la référence non hybride : NCF de classement amélioré) |
| J8 à J11 | Application Streamlit, profil utilisateur, recommandations, explications |
| J12 | Docker, GitHub Actions, script de réentraînement, surveillance |
| J13 à J14 | Tests, rapport, guides, soutenance |

**Rôle de chaque modèle dans la suite :**
- `ncf_final_seed*.keras` (moyenne des 5) → produire le **top-K** à recommander.
- `ncf_best.keras` → afficher une **note prédite** pour un film.
- `user_genre_profile.csv` + ontologie → **explications** et logique floue.

**Points à confirmer avant de continuer :**
- [ ] Code poussé sur GitHub (avec `.gitignore` à jour).
- [ ] Réalisateurs : confirmation de l'abandon avec l'encadrant et le cahier des charges.
- [ ] README et `docs/PLANNING.md` mis à jour (environnement `.venv`, avancement).

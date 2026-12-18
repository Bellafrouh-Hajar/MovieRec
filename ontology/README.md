# Ontologie MovieRec (v2.1)

Socle sémantique du système de recommandation hybride et explicable.

| Fichier | Rôle | Versionné dans Git ? |
|---|---|---|
| `movierec_ontology.owl` | Schéma (classes, relations, propriétés, contraintes) + 2 films d'exemple | oui |
| `build_user_genre_profile.py` | Calcule `data/processed/user_genre_scores.csv` (train uniquement) | oui |
| `fuzzy_sets.py` | Ensembles flous faible / moyen / élevé (réutilisé au J7) | oui |
| `populate_ontology.py` | Peuple l'ontologie depuis les CSV et `mappings.json` | oui |
| `validate_ontology.py` | Compare l'ontologie aux CSV, recalcule les degrés flous, lance HermiT | oui |
| `fuzzy_config.json` | Seuils flous et seuil minimal de films, écrits au peuplement | oui |
| `movierec.owl` | Ontologie complète générée (environ 13 Mo) | oui (acceptable) |
| `movierec_light.owl` | Extrait léger (200 films, 20 utilisateurs) pour Protégé et HermiT | optionnel |

## Ordre d'exécution

```bash
python scripts/download_data.py
# notebooks 01 à 03 : produisent movies_clean.csv, ratings_clean.csv, train.csv, mappings.json
python ontology/build_user_genre_profile.py          # -> data/processed/user_genre_scores.csv
python ontology/populate_ontology.py                 # -> ontology/movierec.owl
python ontology/populate_ontology.py --light         # -> ontology/movierec_light.owl
python ontology/validate_ontology.py                 # comparaison avec les CSV
python ontology/validate_ontology.py --reasoner --partial --file ontology/movierec_light.owl
pytest tests/test_fuzzy_sets.py
```

Dépendances : `pip install owlready2 pandas pytest` (Java requis pour HermiT).
Les scripts fonctionnent quel que soit le nom du dossier. Le raisonneur est lancé sur l'extrait
léger : il est trop lent sur le fichier complet.

## Ce qui change en v2.1

| Changement | Pourquoi |
|---|---|
| `indiceFilm` et `indiceUtilisateur` (lus dans `mappings.json`) | relier l'ontologie aux indices du réseau de neurones |
| Degrés flous stockés : `muFaible`, `muMoyen`, `muEleve` | le J7 n'a plus à les recalculer ; `degre` reste le degré dominant |
| Seuil minimal de films par genre (`--min-films`, 3 par défaut) | écarter les préférences fondées sur 1 ou 2 films |
| Support statistique : `nombreFilmsNotes`, `partFilmsNotes`, `noteMoyenneGenre` | permettre de construire de meilleures explications |
| Les 610 utilisateurs sont tous créés (3 sans préférence) | le lien avec le modèle ne perd personne |
| Profil calculé sur `train.csv` (et non sur un découpage approximatif) | même évaluations que le modèle |
| Fichier de sortie renommé `user_genre_scores.csv` | `user_genre_profile.csv` est déjà utilisé par le notebook 03 avec d'autres colonnes |
| Validation renforcée et tests unitaires du module flou | détecter les incohérences d'indices, de degrés et de prefereGenre |

## Schéma

**5 classes**, deux à deux disjointes : `Film`, `Genre`, `Utilisateur`, `Evaluation`, `PreferenceGenre`.

**8 relations d'objet** : `aPourGenre` (inverse `estGenreDe`), `aEffectue` (inverse `estEffectueePar`),
`concerneFilm`, `prefereGenre`, `pourUtilisateur`, `pourGenre`.

**17 propriétés de données**, toutes fonctionnelles :
- films : `identifiantFilm`, `titre`, `anneeSortie`, `indiceFilm` ;
- genres : `nomGenre` ;
- utilisateurs : `identifiantUtilisateur`, `indiceUtilisateur` ;
- évaluations : `note`, `dateEvaluation` ;
- préférences : `score`, `degre`, `muFaible`, `muMoyen`, `muEleve`, `nombreFilmsNotes`, `partFilmsNotes`, `noteMoyenneGenre`.

## PreferenceGenre et logique floue

Une préférence = `pourUtilisateur` + `pourGenre` + `score` + degrés flous + `degre` (dominant).
Elle n'est créée que si l'utilisateur a noté au moins `min_films` films du genre.

Les trois ensembles flous forment une partition de Ruspini sur le score (somme des degrés = 1) :
les points de croisement sont les terciles `t1` et `t2` des scores conservés (`fuzzy_config.json`),
et la demi-largeur de transition vaut `0,3 × (t2 − t1)`. Le degré dominant coïncide donc avec un
découpage en terciles, mais les trois degrés d'appartenance sont conservés.
`prefereGenre` n'est affirmé que pour les degrés « élevé ».
Les 100 836 évaluations ne sont **pas** importées : seules les préférences le sont.

## Limite connue (à traiter au J7)

Le `score` est la part des films aimés (note >= 4) de l'utilisateur qui appartiennent au genre.
Il suit surtout la fréquence du genre : le Drama est « élevé » pour la grande majorité des
utilisateurs. Pour des explications plus discriminantes, le J7 pourra combiner `score`,
`partFilmsNotes` et `noteMoyenneGenre`, désormais disponibles dans l'ontologie.

## À citer dans le rapport

Reporter les chiffres affichés par `populate_ontology.py` et la ligne de
`validate_ontology.py --reasoner`. Avec `--min-films 3` : 9 742 films, 19 genres, 22 050 relations
film-genre, 610 utilisateurs, 7 385 préférences, extrait léger cohérent selon HermiT.

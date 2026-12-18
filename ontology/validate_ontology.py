"""
MovieRec - Vérification de l'ontologie peuplée (v2.1)

Compare movierec.owl aux CSV et à mappings.json, recalcule les degrés flous
et, avec --reasoner, lance HermiT pour vérifier la cohérence.

Contrôles :
  - films, genres, relations film-genre, années (comme en v2) ;
  - indices du modèle : indiceFilm et indiceUtilisateur identiques à mappings.json ;
  - utilisateurs : tous ceux des mappings sont présents ;
  - préférences : couples (utilisateur, genre) attendus, seuil minimal de films,
    score et nombre de films identiques au profil ;
  - degrés flous : somme égale à 1, valeurs identiques au recalcul depuis le score,
    degré dominant cohérent ;
  - prefereGenre égal exactement aux préférences de degré « élevé » ;
  - aucune évaluation individuelle ajoutée (hors exemple).

Usage :
    python ontology/validate_ontology.py
    python ontology/validate_ontology.py --reasoner --partial --file ontology/movierec_light.owl

HermiT est trop lent sur le fichier complet : lancez-le sur movierec_light.owl
(créé par populate_ontology.py --light).
Code de sortie : 0 si tout est conforme, 1 sinon.
"""
import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import pandas as pd
from owlready2 import default_world, get_ontology, sync_reasoner_hermit
from owlready2.base import OwlReadyInconsistentOntologyError

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fuzzy_sets import LEVELS, degree_of, load_config, memberships  # noqa: E402
from populate_ontology import (DEFAULT_MAPPINGS, DEFAULT_MOVIES, DEFAULT_PROFILE,  # noqa: E402
                               FUZZY_CONFIG, NO_GENRE, ONTO_DIR, extract_year,
                               filter_profile, find_column, load_profile)

ok_all = True
TOL_MU = 1e-3


def check(label, cond, detail=""):
    global ok_all
    ok_all &= bool(cond)
    print(f"[{'OK' if cond else 'ÉCHEC'}] {label} {detail}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", type=Path, default=ONTO_DIR / "movierec.owl")
    ap.add_argument("--movies", type=Path, default=DEFAULT_MOVIES)
    ap.add_argument("--profile", type=Path, default=DEFAULT_PROFILE)
    ap.add_argument("--mappings", type=Path, default=DEFAULT_MAPPINGS)
    ap.add_argument("--fuzzy-config", type=Path, default=FUZZY_CONFIG)
    ap.add_argument("--reasoner", action="store_true", help="lancer HermiT")
    ap.add_argument("--partial", action="store_true",
                    help="fichier extrait (light) : compare seulement les individus présents")
    args = ap.parse_args()

    onto = get_ontology(args.file.resolve().as_posix()).load()
    cfg = load_config(args.fuzzy_config)
    t1, t2, min_films = cfg["t1"], cfg["t2"], cfg["min_films"]
    ratio = cfg.get("crossover_ratio", 0.3)

    films = {int(f.identifiantFilm): f for f in onto.Film.instances()}
    users = {int(u.identifiantUtilisateur): u for u in onto.Utilisateur.instances()}
    mappings = json.loads(args.mappings.read_text(encoding="utf-8"))
    movie2idx = {int(k): int(v) for k, v in mappings["movie2idx"].items()}
    user2idx = {int(k): int(v) for k, v in mappings["user2idx"].items()}

    movies = pd.read_csv(args.movies, encoding="utf-8-sig")
    c_id = find_column(movies, ["movieId", "movie_id"])
    c_title = find_column(movies, ["title", "titre"])
    c_gen = find_column(movies, ["genres", "genre"])
    if args.partial:
        movies = movies[movies[c_id].isin(films)]

    print(f"Fichier : {args.file}")
    print(f"Ensembles flous : t1={t1:.4f}, t2={t2:.4f}, seuil minimal = {min_films} films\n")

    # ---------------------------------------------------------------- films
    csv_genres = {}
    for _, r in movies.iterrows():
        raw = "" if pd.isna(r[c_gen]) else str(r[c_gen]).strip()
        csv_genres[int(r[c_id])] = set() if raw in NO_GENRE else {g.strip() for g in raw.split("|") if g.strip()}

    check("Nombre de films", len(films) == len(movies), f"({len(films)} vs {len(movies)} dans le CSV)")
    check("Mêmes identifiants de films", set(films) == set(csv_genres))
    n_rel_onto = sum(len(f.aPourGenre) for f in films.values())
    n_rel_csv = sum(len(s) for s in csv_genres.values())
    check("Relations film-genre", n_rel_onto == n_rel_csv, f"({n_rel_onto} vs {n_rel_csv})")
    diff = [m for m, f in films.items() if {str(g.nomGenre) for g in f.aPourGenre} != csv_genres.get(m)]
    check("Genres identiques film par film", not diff, f"({len(diff)} différences)")
    check("Nombre de genres", len({str(g.nomGenre) for g in onto.Genre.instances()})
          == len(set().union(*csv_genres.values())))
    n_noyear = sum(extract_year(t) is None for t in movies[c_title])
    n_year = sum(f.anneeSortie is not None for f in films.values())
    check("Années", n_year == len(movies) - n_noyear, f"({n_year} films avec année, {n_noyear} sans)")
    print(f"      Films sans genre : {sum(not s for s in csv_genres.values())}")

    # ------------------------------------------------- indices du modèle
    bad_f = [m for m, f in films.items() if f.indiceFilm is None or int(f.indiceFilm) != movie2idx.get(m)]
    check("Indices des films (mappings.json)", not bad_f, f"({len(bad_f)} différences)")
    if args.partial:
        check("Utilisateurs présents connus des mappings", set(users) <= set(user2idx),
              f"({len(users)} utilisateurs dans l'extrait)")
    else:
        check("Tous les utilisateurs des mappings sont présents", set(users) == set(user2idx),
              f"({len(users)} vs {len(user2idx)})")
    bad_u = [u for u, o in users.items() if u in user2idx and
             (o.indiceUtilisateur is None or int(o.indiceUtilisateur) != user2idx[u])]
    check("Indices des utilisateurs (mappings.json)", not bad_u, f"({len(bad_u)} différences)")

    # ----------------------------------------------------------- préférences
    profile = filter_profile(load_profile(args.profile), min_films)
    known = {str(g.nomGenre).lower() for g in onto.Genre.instances()}
    profile = profile[profile["genre"].str.lower().isin(known)]
    if args.partial:
        profile = profile[profile["userId"].isin(users)]
    prefs = list(onto.PreferenceGenre.instances())

    check("Préférences de genre", len(prefs) == len(profile), f"({len(prefs)} vs {len(profile)})")
    shape_ok = all(p.pourUtilisateur and p.pourGenre and p.score is not None and p.degre in LEVELS
                   for p in prefs)
    check("Chaque préférence a utilisateur, genre, score, degré", shape_ok)

    pairs_onto = {(int(p.pourUtilisateur.identifiantUtilisateur), str(p.pourGenre.nomGenre).lower())
                  for p in prefs if p.pourUtilisateur and p.pourGenre}
    pairs_csv = set(zip(profile["userId"], profile["genre"].str.lower()))
    check("Couples (utilisateur, genre) attendus", pairs_onto == pairs_csv,
          f"({len(pairs_onto ^ pairs_csv)} différences)")
    check("Seuil minimal de films respecté",
          all(p.nombreFilmsNotes is not None and p.nombreFilmsNotes >= min_films for p in prefs),
          f"(>= {min_films} films)")

    csv_index = {(r.userId, r.genre.lower()): r for r in profile.itertuples(index=False)}
    bad_score = bad_n = 0
    for p in prefs:
        key = (int(p.pourUtilisateur.identifiantUtilisateur), str(p.pourGenre.nomGenre).lower())
        r = csv_index.get(key)
        if r is None:
            continue
        bad_score += abs(float(p.score) - round(float(r.score), 6)) > 1e-6
        bad_n += int(p.nombreFilmsNotes) != int(r.n_rated)
    check("Scores identiques au profil", bad_score == 0, f"({bad_score} différences)")
    check("Nombres de films identiques au profil", bad_n == 0, f"({bad_n} différences)")

    # ----------------------------------------------------------- degrés flous
    bad_sum = bad_mu = bad_dom = 0
    for p in prefs:
        mu = {"faible": p.muFaible, "moyen": p.muMoyen, "élevé": p.muEleve}
        if any(v is None for v in mu.values()):
            bad_sum += 1
            continue
        bad_sum += abs(sum(mu.values()) - 1) > TOL_MU
        exp = memberships(float(p.score), t1, t2, ratio)
        bad_mu += any(abs(mu[k] - exp[k]) > TOL_MU for k in LEVELS)
        bad_dom += p.degre != degree_of(float(p.score), t1, t2, ratio)
    check("Degrés flous : somme égale à 1", bad_sum == 0, f"({bad_sum} anomalies)")
    check("Degrés flous identiques au recalcul depuis le score", bad_mu == 0, f"({bad_mu} anomalies)")
    check("Degré dominant cohérent avec les degrés flous", bad_dom == 0, f"({bad_dom} anomalies)")

    high = defaultdict(set)
    for p in prefs:
        if p.degre == "élevé":
            high[int(p.pourUtilisateur.identifiantUtilisateur)].add(p.pourGenre)
    shortcut = {u: set(o.prefereGenre) for u, o in users.items() if o.prefereGenre}
    # l'utilisateur d'exemple du schéma n'a pas de préférence : on compare seulement les autres
    check("prefereGenre = préférences de degré « élevé »", shortcut == dict(high),
          f"({sum(len(v) for v in high.values())} relations)")

    check("Aucune évaluation individuelle ajoutée (hors exemple)", len(list(onto.Evaluation.instances())) <= 1)

    # ------------------------------------------------------------- raisonneur
    if args.reasoner:
        print("\nLancement de HermiT (peut être long)...")
        t = time.time()
        try:
            with onto:
                sync_reasoner_hermit(infer_property_values=False)
            incoh = list(default_world.inconsistent_classes())
            check("Ontologie cohérente (HermiT)", not incoh,
                  f"(classes incohérentes : {incoh}) en {time.time() - t:.1f} s")
        except OwlReadyInconsistentOntologyError:
            check("Ontologie cohérente (HermiT)", False,
                  "(ontologie INCOHÉRENTE : contrainte violée, ex. disjonction ou propriété fonctionnelle)")

    print("\nRÉSULTAT :", "TOUT EST CONFORME" if ok_all else "DES VÉRIFICATIONS ONT ÉCHOUÉ")
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()

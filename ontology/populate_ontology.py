"""
MovieRec - Peuplement de l'ontologie avec Owlready2 (v2.1)

Entrées (data/processed/) :
    movies_clean.csv          movieId, title, genres ("A|B|C")
    mappings.json             indices du réseau de neurones (notebook 03)
    user_genre_scores.csv     profil de genres par utilisateur, sans fuite
                              (créé par build_user_genre_profile.py)

Schéma source : ontology/movierec_ontology.owl
Sorties       : ontology/movierec.owl          (complet)
                ontology/movierec_light.owl    (avec --light : extrait pour Protégé / HermiT)
                ontology/fuzzy_config.json     (seuils des ensembles flous, seuil minimal)

Ce que fait le script :
  - peuple tous les films (avec leur indice dans le modèle), genres et relations film-genre ;
  - peuple tous les utilisateurs des mappings (avec leur indice dans le modèle) ;
  - crée une PreferenceGenre par couple (utilisateur, genre) ayant au moins
    --min-films films notés : score, degrés flous (muFaible, muMoyen, muEleve),
    degré dominant, nombre de films notés, part de films notés, note moyenne ;
  - n'ajoute PAS les évaluations individuelles.

Usage :
    python ontology/populate_ontology.py
    python ontology/populate_ontology.py --min-films 5
    python ontology/populate_ontology.py --light
"""
import argparse
import json
import re
import sys
import unicodedata
from pathlib import Path

import pandas as pd
from owlready2 import get_ontology

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fuzzy_sets import (CROSSOVER_RATIO, degree_of, memberships,  # noqa: E402
                        save_config, thresholds_from_scores)

PROJECT_DIR = Path(__file__).resolve().parent.parent
PROC = PROJECT_DIR / "data" / "processed"
DEFAULT_MOVIES = PROC / "movies_clean.csv"
DEFAULT_PROFILE = PROC / "user_genre_scores.csv"
DEFAULT_MAPPINGS = PROC / "mappings.json"
ONTO_DIR = Path(__file__).resolve().parent  # dossier du script (ontology/, ontology_V1/, ...)
SCHEMA_FILE = ONTO_DIR / "movierec_ontology.owl"
FUZZY_CONFIG = ONTO_DIR / "fuzzy_config.json"

NO_GENRE = {"", "(no genres listed)"}
MIN_FILMS_DEFAULT = 3


# ---------------------------------------------------------------- utilitaires
def find_column(df, names, required=True):
    """Trouve une colonne en ignorant casse et espaces."""
    cols = {str(c).strip().lower(): c for c in df.columns}
    for n in names:
        if n.lower() in cols:
            return cols[n.lower()]
    if required:
        raise ValueError(f"Colonne introuvable parmi {names}. Colonnes : {list(df.columns)}")
    return None


def clean_name(text):
    text = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_") or "Inconnu"


def extract_year(title):
    m = re.search(r"\((\d{4})\)\s*$", str(title))
    return int(m.group(1)) if m else None


def load_profile(path):
    """
    Retourne un DataFrame : userId, genre, score, n_rated, share_rated, avg_rating.

    Format attendu : celui de build_user_genre_profile.py (une ligne par couple
    utilisateur-genre). `n_rated` est obligatoire (seuil minimal de films).
    """
    df = pd.read_csv(path, encoding="utf-8-sig")
    share_col = find_column(df, ["share_rated", "frequency"], required=False)
    avg_col = find_column(df, ["avg_rating", "mean_rating"], required=False)
    out = pd.DataFrame({
        "userId": df[find_column(df, ["userId", "user_id"])].astype(int),
        "genre": df[find_column(df, ["genre", "genres", "nomGenre"])],
        "score": df[find_column(df, ["score", "pref_score", "preference"])].astype(float),
        "n_rated": df[find_column(df, ["n_rated", "n_ratings"])].astype(int),
        "share_rated": df[share_col] if share_col else float("nan"),
        "avg_rating": df[avg_col] if avg_col else float("nan"),
    })
    out = out.dropna(subset=["userId", "genre", "score", "n_rated"])
    return out[out["score"] > 0].reset_index(drop=True)


def filter_profile(profile, min_films):
    """Garde les préférences ayant au moins `min_films` films notés dans le genre."""
    return profile[profile["n_rated"] >= min_films].reset_index(drop=True)


# ---------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--movies", type=Path, default=DEFAULT_MOVIES)
    ap.add_argument("--profile", type=Path, default=DEFAULT_PROFILE)
    ap.add_argument("--mappings", type=Path, default=DEFAULT_MAPPINGS)
    ap.add_argument("--schema", type=Path, default=SCHEMA_FILE)
    ap.add_argument("--output", type=Path, default=None)
    ap.add_argument("--min-films", type=int, default=MIN_FILMS_DEFAULT,
                    help="nombre minimal de films notés dans un genre pour créer une préférence")
    ap.add_argument("--light", action="store_true",
                    help="extrait léger (200 films, 20 utilisateurs) pour Protégé/HermiT")
    ap.add_argument("--light-films", type=int, default=200)
    ap.add_argument("--light-users", type=int, default=20)
    args = ap.parse_args()

    out_file = args.output or (ONTO_DIR / ("movierec_light.owl" if args.light else "movierec.owl"))

    for f in (args.movies, args.profile, args.mappings, args.schema):
        if not f.exists():
            raise FileNotFoundError(
                f"Fichier introuvable : {f}\n"
                "Ordre : notebooks 01 à 03, puis python ontology/build_user_genre_profile.py")

    movies = pd.read_csv(args.movies, encoding="utf-8-sig")
    c_id = find_column(movies, ["movieId", "movie_id"])
    c_title = find_column(movies, ["title", "titre"])
    c_genres = find_column(movies, ["genres", "genre"])
    movies = movies.dropna(subset=[c_id, c_title]).sort_values(c_id)

    mappings = json.loads(args.mappings.read_text(encoding="utf-8"))
    movie2idx = {int(k): int(v) for k, v in mappings["movie2idx"].items()}
    user2idx = {int(k): int(v) for k, v in mappings["user2idx"].items()}
    missing = set(movies[c_id].astype(int)) - set(movie2idx)
    if missing:
        raise ValueError(f"{len(missing)} films absents de mappings.json (ex. {sorted(missing)[:5]})")

    # Profil : seuil minimal, puis seuils flous calculés sur le profil COMPLET
    raw_profile = load_profile(args.profile)
    profile = filter_profile(raw_profile, args.min_films)
    t1, t2 = thresholds_from_scores(profile["score"])
    save_config(FUZZY_CONFIG, t1, t2, args.min_films)

    if args.light:
        movies = movies.head(args.light_films)
        keep = sorted(profile["userId"].unique())[: args.light_users]
        profile = profile[profile["userId"].isin(keep)]
        user2idx = {u: i for u, i in user2idx.items() if u in set(keep)}

    onto = get_ontology(args.schema.resolve().as_posix()).load()
    Film, Genre, User, Pref = onto.Film, onto.Genre, onto.Utilisateur, onto.PreferenceGenre

    # Index des individus déjà présents dans le schéma (évite les doublons).
    films = {int(f.identifiantFilm): f for f in Film.instances() if f.identifiantFilm is not None}
    genres = {str(g.nomGenre).strip().lower(): g for g in Genre.instances() if g.nomGenre}
    users = {int(u.identifiantUtilisateur): u for u in User.instances()
             if u.identifiantUtilisateur is not None}

    stats = dict(films=0, genres=0, users=0, prefs=0, no_genre=0, high=0,
                 by_level={"faible": 0, "moyen": 0, "élevé": 0}, dropped_min=len(raw_profile) - len(
                     filter_profile(raw_profile, args.min_films)))

    with onto:
        # ---- films (avec indice du modèle), genres, relations film-genre
        for _, row in movies.iterrows():
            mid, title = int(row[c_id]), str(row[c_title]).strip()
            film = films.get(mid)
            if film is None:
                film = Film(f"Film_{mid}")
                films[mid] = film
                stats["films"] += 1
            # propriétés fonctionnelles : valeur scalaire (pas de liste)
            film.identifiantFilm = mid
            film.titre = title
            film.indiceFilm = movie2idx[mid]
            year = extract_year(title)
            if year is not None:
                film.anneeSortie = year

            raw = "" if pd.isna(row[c_genres]) else str(row[c_genres]).strip()
            if raw in NO_GENRE:
                stats["no_genre"] += 1
                continue
            for name in (g.strip() for g in raw.split("|") if g.strip()):
                key = name.lower()
                if key not in genres:
                    g = Genre("Genre_" + clean_name(name))
                    g.nomGenre = name
                    genres[key] = g
                    stats["genres"] += 1
                if genres[key] not in film.aPourGenre:
                    film.aPourGenre.append(genres[key])

        # ---- utilisateurs (tous ceux des mappings, avec indice du modèle)
        for uid, idx in sorted(user2idx.items()):
            user = users.get(uid)
            if user is None:
                user = User(f"Utilisateur_{uid}")
                user.identifiantUtilisateur = uid
                users[uid] = user
                stats["users"] += 1
            user.indiceUtilisateur = idx
        for uid, user in users.items():          # exemples du schéma : indice aussi
            if uid in user2idx and user.indiceUtilisateur is None:
                user.indiceUtilisateur = user2idx[uid]

        # ---- préférences de genre avec degrés flous
        for _, r in profile.iterrows():
            uid = int(r["userId"])
            user = users.get(uid)
            g = genres.get(str(r["genre"]).strip().lower())
            if user is None or g is None:  # utilisateur ou genre hors de l'extrait / du catalogue
                continue
            score = round(float(r["score"]), 6)
            mu = memberships(score, t1, t2)
            level = degree_of(score, t1, t2)

            p = Pref(f"Pref_{uid}_{clean_name(r['genre'])}")
            p.pourUtilisateur = user
            p.pourGenre = g
            p.score = score
            p.degre = level
            p.muFaible = round(mu["faible"], 4)
            p.muMoyen = round(mu["moyen"], 4)
            p.muEleve = round(mu["élevé"], 4)
            p.nombreFilmsNotes = int(r["n_rated"])
            if pd.notna(r["share_rated"]):
                p.partFilmsNotes = round(float(r["share_rated"]), 6)
            if pd.notna(r["avg_rating"]):
                p.noteMoyenneGenre = round(float(r["avg_rating"]), 3)
            if level == "élevé" and g not in user.prefereGenre:
                user.prefereGenre.append(g)
                stats["high"] += 1
            stats["prefs"] += 1
            stats["by_level"][level] += 1

    onto.save(file=str(out_file), format="rdfxml")

    n_rel = sum(len(f.aPourGenre) for f in films.values())
    d = CROSSOVER_RATIO * (t2 - t1)
    print("=" * 60)
    print("  PEUPLEMENT MOVIEREC v2.1" + ("  (extrait léger)" if args.light else ""))
    print("=" * 60)
    print(f"Films créés / total          : {stats['films']} / {len(films)}")
    print(f"Genres créés / total         : {stats['genres']} / {len(genres)}")
    print(f"Relations film-genre (TOTAL) : {n_rel}")
    print(f"Films sans genre             : {stats['no_genre']}")
    print(f"Utilisateurs créés / total   : {stats['users']} / {len(users)}")
    print(f"Seuil minimal de films       : {args.min_films} (préférences écartées : {stats['dropped_min']})")
    print(f"Préférences créées           : {stats['prefs']}  {stats['by_level']}")
    print(f"Relations prefereGenre       : {stats['high']}")
    print(f"Ensembles flous              : t1={t1:.4f}, t2={t2:.4f}, demi-transition={d:.4f}")
    print(f"Fichier écrit                : {out_file}")


if __name__ == "__main__":
    main()

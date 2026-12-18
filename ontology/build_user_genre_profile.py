"""
MovieRec - Construction de data/processed/user_genre_profile.csv

Pour chaque utilisateur et chaque genre, calcule à quel point l'utilisateur
aime ce genre, UNIQUEMENT à partir de ses évaluations d'entraînement.

Anti-fuite de données : seules les évaluations d'entraînement entrent dans le profil.
Par défaut, le script utilise data/processed/train.csv (notebook 03) : le profil est
alors calculé sur exactement les mêmes évaluations que le modèle. Si ce fichier est
absent, il retombe sur un découpage temporel approximatif (--train-frac), à éviter.

Fichier produit : data/processed/user_genre_scores.csv
(et non user_genre_profile.csv, nom déjà utilisé par le notebook 03 avec d'autres colonnes).

Colonnes produites :
    userId, genre,
    score           part des films AIMÉS (note >= seuil) de l'utilisateur qui
                    appartiennent au genre, dans [0, 1]   <- utilisé par l'ontologie
    n_rated         nombre de films notés du genre
    share_rated     part des films notés qui sont du genre, dans [0, 1]
    avg_rating      note moyenne donnée aux films du genre

Usage :
    python ontology/build_user_genre_profile.py
    python ontology/build_user_genre_profile.py --train-file data/processed/train.csv --output data/processed/user_genre_scores.csv
"""
import argparse
from pathlib import Path

import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
PROC = PROJECT_DIR / "data" / "processed"
DEFAULT_TRAIN = PROC / "train.csv"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ratings", type=Path, default=PROC / "ratings_clean.csv")
    ap.add_argument("--movies-genres", type=Path, default=PROC / "movies_genres.csv")
    ap.add_argument("--train-file", type=Path, default=DEFAULT_TRAIN if DEFAULT_TRAIN.exists() else None,
                    help="CSV userId,movieId des évaluations d'entraînement (défaut : data/processed/train.csv)")
    ap.add_argument("--train-frac", type=float, default=0.8)
    ap.add_argument("--like-threshold", type=float, default=4.0)
    ap.add_argument("--output", type=Path, default=PROC / "user_genre_scores.csv")
    args = ap.parse_args()

    ratings = pd.read_csv(args.ratings, encoding="utf-8-sig")
    mg = pd.read_csv(args.movies_genres, encoding="utf-8-sig")
    mg = mg[~mg["genre"].isin(["(no genres listed)", ""])].dropna()

    if not args.train_file:
        print("ATTENTION : train.csv introuvable, découpage temporel approximatif utilisé. "
              "Exécutez notebooks/03_training_data.ipynb pour un profil cohérent avec le modèle.")
    if args.train_file:
        keys = pd.read_csv(args.train_file, usecols=["userId", "movieId"]).drop_duplicates()
        train = ratings.merge(keys, on=["userId", "movieId"])
        mode = f"découpage fourni ({args.train_file.name})"
    else:
        ratings = ratings.sort_values(["userId", "timestamp", "movieId"])
        rank = ratings.groupby("userId").cumcount()
        size = ratings.groupby("userId")["movieId"].transform("size")
        train = ratings[rank < (size * args.train_frac).astype(int)]
        mode = f"{int(args.train_frac * 100)} % les plus anciennes évaluations de chaque utilisateur"

    totals = train.groupby("userId").agg(n_total=("rating", "size"))
    liked_tot = (train[train["rating"] >= args.like_threshold]
                 .groupby("userId").size().rename("n_liked_total"))

    j = train.merge(mg, on="movieId")  # une ligne par (évaluation, genre)
    j["liked"] = (j["rating"] >= args.like_threshold).astype(int)
    prof = (j.groupby(["userId", "genre"])
              .agg(n_rated=("rating", "size"), n_liked=("liked", "sum"),
                   avg_rating=("rating", "mean"))
              .reset_index())
    prof = prof.merge(totals, on="userId").merge(liked_tot, on="userId", how="left")
    prof["n_liked_total"] = prof["n_liked_total"].fillna(0)
    prof["score"] = (prof["n_liked"] / prof["n_liked_total"].where(prof["n_liked_total"] > 0)).fillna(0)
    prof["share_rated"] = prof["n_rated"] / prof["n_total"]
    out = prof[["userId", "genre", "score", "n_rated", "share_rated", "avg_rating"]].round(
        {"score": 6, "share_rated": 6, "avg_rating": 3})
    out = out[out["score"] > 0].sort_values(["userId", "score"], ascending=[True, False])
    out.to_csv(args.output, index=False)

    print(f"Évaluations d'entraînement utilisées : {len(train)} sur {len(ratings)} ({mode})")
    print(f"Utilisateurs : {out['userId'].nunique()} | genres : {out['genre'].nunique()} | lignes : {len(out)}")
    print(f"Fichier écrit : {args.output}")


if __name__ == "__main__":
    main()

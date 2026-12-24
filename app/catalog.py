"""
MovieRec - Catalogue de films (partie « données » de l'application, J8).

Toutes les fonctions sont indépendantes de Streamlit pour pouvoir être testées.
Le catalogue vient des fichiers produits par les notebooks 01 et 03 :
`movies_clean.csv`, `ratings_clean.csv` et `movie_features.csv` (dans data/processed).
"""
import math
import re
import unicodedata
from pathlib import Path

import pandas as pd

NO_GENRE = "(no genres listed)"
SORT_OPTIONS = {
    "Popularité (nombre de notes)": ("n_ratings", False),
    "Note moyenne": ("mean_rating", False),
    "Année (récent d'abord)": ("year", False),
    "Année (ancien d'abord)": ("year", True),
    "Titre (A → Z)": ("title", True),
}


def normalize(text):
    """Minuscules, sans accents : pour une recherche tolérante."""
    text = unicodedata.normalize("NFKD", str(text))
    return "".join(c for c in text if not unicodedata.combining(c)).lower().strip()


def processed_dir(root):
    return Path(root) / "data" / "processed"


def load_ratings(root):
    return pd.read_csv(processed_dir(root) / "ratings_clean.csv", usecols=["userId", "movieId", "rating"])


def load_catalog(root, ratings=None):
    """
    Une ligne par film : movie_idx, movieId, title, year, genres (liste),
    genres_text, n_ratings, mean_rating (NaN si jamais noté).
    `movie_idx` est l'indice utilisé par le réseau de neurones et l'ontologie.
    """
    folder = processed_dir(root)
    movies = pd.read_csv(folder / "movies_clean.csv")
    features = pd.read_csv(folder / "movie_features.csv", usecols=["movieId", "movie_idx", "year", "year_missing"])
    ratings = load_ratings(root) if ratings is None else ratings

    df = movies.merge(features, on="movieId", how="left")
    df["year"] = df["year"].where(df["year_missing"] == 0)          # année réelle, sinon vide
    df["genres"] = df["genres"].fillna(NO_GENRE).str.split("|").apply(
        lambda g: [] if g == [NO_GENRE] else g)
    df["genres_text"] = df["genres"].apply(lambda g: ", ".join(g) if g else "Aucun genre")

    stats = ratings.groupby("movieId")["rating"].agg(n_ratings="size", mean_rating="mean")
    df = df.merge(stats, left_on="movieId", right_index=True, how="left")
    df["n_ratings"] = df["n_ratings"].fillna(0).astype(int)
    df["mean_rating"] = df["mean_rating"].round(2)
    df["search_key"] = df["title"].map(normalize)
    cols = ["movie_idx", "movieId", "title", "year", "genres", "genres_text", "n_ratings", "mean_rating", "search_key"]
    return df[cols].reset_index(drop=True)


def all_genres(catalog):
    return sorted({g for genres in catalog["genres"] for g in genres})


def search(catalog, text="", genres=(), match_all=False, year_range=None,
           min_ratings=0, sort="Popularité (nombre de notes)"):
    """
    Filtre et trie le catalogue.
      text        : morceau de titre (sans tenir compte des accents ni des majuscules)
      genres      : genres demandés ; match_all=True : le film doit avoir TOUS ces genres
      year_range  : (année min, année max) ; les films sans année sont exclus si une plage est donnée
      min_ratings : nombre minimal de notes
    """
    out = catalog
    key = normalize(text)
    if key:
        out = out[out["search_key"].str.contains(key, regex=False)]
    if genres:
        wanted = set(genres)
        test = (lambda g: wanted <= set(g)) if match_all else (lambda g: bool(wanted & set(g)))
        out = out[out["genres"].apply(test)]
    if year_range is not None:
        out = out[out["year"].between(year_range[0], year_range[1])]
    if min_ratings:
        out = out[out["n_ratings"] >= min_ratings]
    column, ascending = SORT_OPTIONS.get(sort, SORT_OPTIONS["Popularité (nombre de notes)"])
    return out.sort_values(column, ascending=ascending, na_position="last", kind="stable")


def paginate(df, page, page_size=20):
    """Retourne (lignes de la page, nombre total de pages). `page` commence à 1."""
    pages = max(1, -(-len(df) // page_size))
    page = min(max(1, page), pages)
    return df.iloc[(page - 1) * page_size: page * page_size], pages


def rating_distribution(ratings, movie_id):
    """Nombre de notes pour chaque valeur possible (0,5 à 5), pour la fiche d'un film."""
    values = [x / 2 for x in range(1, 11)]
    counts = ratings.loc[ratings["movieId"] == movie_id, "rating"].value_counts()
    return pd.Series([int(counts.get(v, 0)) for v in values], index=values, name="notes")


# ----------------------------------------------------------------- présentation
_ARTICLE = re.compile(r"^(?P<name>.+?), (?P<art>The|A|An|Le|La|Les|L'|Il|Das|Der|Die|El|Los|Las)$")
_ALT = re.compile(r"\s*\([^()]*\)$")
_YEAR = re.compile(r"\s*\((\d{4})(?:[-–]\d{0,4})?\)\s*$")


def display_title(title):
    """« Shawshank Redemption, The (1994) » -> « The Shawshank Redemption » (sans l'année)."""
    t = _YEAR.sub("", str(title)).strip()
    while True:                                   # retire les titres alternatifs « (a.k.a. …) », « (Titre original) »
        shorter = _ALT.sub("", t).strip()
        if shorter == t or not shorter:
            break
        t = shorter
    m = _ARTICLE.match(t)
    if m:
        art = m.group("art")
        t = art + ("" if art.endswith("'") else " ") + m.group("name")
    return t


def load_links(root):
    """movieId -> tmdbId / imdbId, depuis links.csv du jeu de données brut (vide si absent)."""
    path = Path(root) / "data" / "original" / "ml-latest-small" / "links.csv"
    if not path.exists():
        return pd.DataFrame(columns=["movieId", "imdbId", "tmdbId"])
    return pd.read_csv(path, dtype={"imdbId": "Int64", "tmdbId": "Int64"})


def with_links(catalog, links):
    out = catalog.merge(links, on="movieId", how="left")
    out["display_title"] = out["title"].map(display_title)
    return out


def similar_films(catalog, movie_idx, k=6, min_ratings=20):
    """Films aux genres proches (indice de Jaccard), les plus populaires en cas d'égalité."""
    row = catalog.loc[catalog["movie_idx"] == movie_idx].iloc[0]
    base = set(row["genres"])
    if not base:
        return catalog.iloc[0:0]
    pool = catalog[(catalog["movie_idx"] != movie_idx) & (catalog["n_ratings"] >= min_ratings)].copy()
    pool["sim"] = pool["genres"].apply(lambda g: len(base & set(g)) / len(base | set(g)) if g else 0.0)
    pool["rank"] = pool["sim"] + 0.001 * pool["n_ratings"].apply(math.log1p)
    return pool.sort_values("rank", ascending=False).head(k).drop(columns=["rank"])


def featured_film(catalog, today, min_ratings=100):
    """Film mis en avant : change chaque jour, choisi parmi les mieux notés (assez de notes)."""
    pool = catalog[catalog["n_ratings"] >= min_ratings].sort_values("mean_rating", ascending=False).head(40)
    return pool.iloc[int(today.toordinal()) % len(pool)]


def shelf(catalog, kind, k=12, genre=None):
    """Rayons de l'accueil : populaires, mieux notés, classiques, par genre."""
    df = catalog
    if kind == "populaires":
        return df.sort_values("n_ratings", ascending=False).head(k)
    if kind == "mieux_notes":
        return df[df["n_ratings"] >= 50].sort_values(["mean_rating", "n_ratings"], ascending=False).head(k)
    if kind == "classiques":
        return df[(df["year"] < 1980) & (df["n_ratings"] >= 30)].sort_values("mean_rating", ascending=False).head(k)
    if kind == "genre":
        sub = df[df["genres"].apply(lambda g: genre in g) & (df["n_ratings"] >= 30)]
        return sub.sort_values(["mean_rating", "n_ratings"], ascending=False).head(k)
    raise ValueError(kind)


def starter_films(catalog, k=12, min_ratings=100, max_per_genre=2, exclude=()):
    """
    Films connus et variés pour le questionnaire de démarrage : les plus populaires, en limitant
    le nombre de films par genre pour couvrir des goûts différents.
    """
    pool = catalog[(catalog["n_ratings"] >= min_ratings) & ~catalog["movieId"].isin(set(exclude))]
    pool = pool.sort_values("n_ratings", ascending=False)
    used, chosen = {}, []
    for idx, genres in pool["genres"].items():
        if all(used.get(g, 0) < max_per_genre for g in genres):
            chosen.append(idx)
            for g in genres:
                used[g] = used.get(g, 0) + 1
        if len(chosen) == k:
            break
    return pool.loc[chosen]

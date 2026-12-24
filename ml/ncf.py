"""
MovieRec - Modèle NCF de classement (code partagé).

Reprend l'architecture et l'entraînement du notebook 07 pour que le notebook 08,
le script de réentraînement (J12) et l'application utilisent le même code.

Principe : retour implicite. Positif = film noté dans l'historique ; négatifs = films
non notés tirés au hasard (N_NEG par positif, retirés à chaque époque). Les genres et
l'année du film (21 caractéristiques) sont ajoutés à l'embedding du film.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

N_NEG = 4


# --------------------------------------------------------------- ressources
def load_resources(root):
    """Charge train/val/test, mappings et caractéristiques des films."""
    processed = Path(root) / "data" / "processed"
    train, val, test = (pd.read_csv(processed / f"{n}.csv") for n in ("train", "val", "test"))
    mappings = json.loads((processed / "mappings.json").read_text(encoding="utf-8"))
    features = pd.read_csv(processed / "movie_features.csv").sort_values("movie_idx")
    feature_cols = ["year_norm", "year_missing"] + mappings["genres"]
    return {
        "train": train, "val": val, "test": test,
        "mappings": mappings,
        "n_users": len(mappings["user2idx"]),
        "n_movies": len(mappings["movie2idx"]),
        "features": features[feature_cols].to_numpy(dtype="float32"),
        "feature_cols": feature_cols,
    }


# ------------------------------------------------------------------ modèle
def build_model(n_users, n_movies, features, use_features=True, dim=32, l2=1e-5):
    import keras
    from keras import layers, regularizers

    user = keras.Input(shape=(1,), dtype="int32")
    movie = keras.Input(shape=(1,), dtype="int32")

    def embed(n, size, x):
        layer = layers.Embedding(n, size, embeddings_regularizer=regularizers.l2(l2),
                                 embeddings_initializer=keras.initializers.RandomNormal(stddev=0.05))
        return layers.Flatten()(layer(x))

    u, m, item_bias = embed(n_users, dim, user), embed(n_movies, dim, movie), embed(n_movies, 1, movie)
    if use_features:
        feature_layer = layers.Embedding(n_movies, features.shape[1], trainable=False)
        f = layers.Flatten()(feature_layer(movie))
        m = layers.Add()([m, layers.Dense(dim, use_bias=False, kernel_regularizer=regularizers.l2(l2))(f)])
        item_bias = layers.Add()([item_bias, layers.Dense(1, use_bias=False,
                                                          kernel_regularizer=regularizers.l2(l2))(f)])
    product = layers.Multiply()([u, m])
    x = layers.Concatenate()([u, m, product])
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(0.2)(x)
    x = layers.Dense(32, activation="relu")(x)
    logit = layers.Add()([layers.Dense(1)(layers.Concatenate()([product, x])), item_bias])
    model = keras.Model([user, movie], logit)
    if use_features:
        feature_layer.set_weights([features])
    model.compile(optimizer=keras.optimizers.Adam(1e-3),
                  loss=keras.losses.BinaryCrossentropy(from_logits=True))
    return model


# --------------------------------------------------- candidats et échantillonnage
def make_setup(history, n_users):
    """Candidats = films présents dans l'historique ; grilles (utilisateur, film) pour le scoring."""
    cand = np.sort(history["movie_idx"].unique())
    return {
        "cand": cand,
        "col": {m: j for j, m in enumerate(cand)},
        "pop": history.groupby("movie_idx").size().loc[cand].to_numpy().astype("float64"),
        "users": np.repeat(np.arange(n_users), len(cand))[:, None],
        "movies": np.tile(cand, n_users)[:, None],
        "n_users": n_users,
    }


def seen_mask(history, setup):
    """Matrice booléenne (utilisateur, candidat) des films déjà notés."""
    mask = np.zeros((setup["n_users"], len(setup["cand"])), dtype=bool)
    h = history[history["movie_idx"].isin(setup["cand"])]
    mask[h["user_idx"], h["movie_idx"].map(setup["col"])] = True
    return mask


def make_sampler(history, setup):
    users = history["user_idx"].to_numpy()
    cols = history["movie_idx"].map(setup["col"]).to_numpy()
    seen = seen_mask(history, setup)

    def sample(rng):
        neg_users = np.repeat(users, N_NEG)
        neg_cols = rng.integers(0, len(setup["cand"]), len(neg_users))
        bad = seen[neg_users, neg_cols]
        while bad.any():
            neg_cols[bad] = rng.integers(0, len(setup["cand"]), bad.sum())
            bad = seen[neg_users, neg_cols]
        u = np.concatenate([users, neg_users])
        c = np.concatenate([cols, neg_cols])
        y = np.concatenate([np.ones(len(users)), np.zeros(len(neg_users))])
        order = rng.permutation(len(y))
        return [u[order, None], setup["cand"][c[order]][:, None]], y[order]
    return sample


def score_all(model, setup):
    """Scores (logits) de tous les films candidats pour tous les utilisateurs."""
    out = model.predict([setup["users"], setup["movies"]], batch_size=16384, verbose=0)
    return out.reshape(setup["n_users"], len(setup["cand"]))


def train_model(resources, history, setup, seed, epochs, use_features=True):
    """Entraîne un modèle sur `history` (graine fixée)."""
    import keras
    keras.utils.set_random_seed(seed)
    rng = np.random.default_rng(seed)
    model = build_model(resources["n_users"], resources["n_movies"], resources["features"], use_features)
    sample = make_sampler(history, setup)
    for _ in range(epochs):
        x, y = sample(rng)
        model.fit(x, y, batch_size=1024, epochs=1, verbose=0)
    return model

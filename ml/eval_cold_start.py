"""
Simulation du démarrage à froid (J10) : choix des pondérations du moteur pour les nouveaux profils.

    python -m ml.eval_cold_start

Protocole : les 610 utilisateurs sont séparés au hasard en deux groupes.
  * groupe A (305) : sert de « connaissance » (similarités entre films, qualité des films) ;
  * groupe B (305) : « nouveaux utilisateurs ». Leurs n premières notes (par date) forment le profil ;
    on recommande 10 films et on regarde combien sont des films qu'ils ont aimés (note >= 4) plus tard.
Mesures : NDCG@10, précision@10, chevauchement moyen des listes entre utilisateurs (plus il est bas,
plus les listes sont personnalisées) et popularité moyenne des films proposés.
Ce protocole n'est pas celui du J5/J7 (découpage temporel avec tous les films candidats) : les chiffres
ne sont pas comparables entre eux, seulement entre les lignes de ce tableau.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.catalog import load_catalog  # noqa: E402
from app.recommend import ColdStartRecommender  # noqa: E402
from ml.knowledge import KnowledgeBase  # noqa: E402

CONFIGS = {
    "qualité seule":                  (dict(cf=0, sem=0, qual=1), 0.0),
    "genres (ontologie) seuls":       (dict(cf=0, sem=1, qual=0), 0.0),
    "similarité entre films seule":   (dict(cf=1, sem=0, qual=0), 0.0),
    "similarité + qualité":           (dict(cf=1, sem=0, qual=0.5), 0.0),
    "similarité + genres + qualité":  (dict(cf=1, sem=0.25, qual=0.5), 0.0),
    "retenu : avec frein popularité 0,1": (dict(cf=1, sem=0.25, qual=0.5), 0.1),
}


def dcg(rel):
    return sum(r / np.log2(i + 2) for i, r in enumerate(rel))


def run(kb, catalog, ratings_a, ratings_b, by_id, n, weights, power):
    rec = ColdStartRecommender(kb, catalog, ratings_a, weights=weights, pop_power=power)
    ndcg, prec, tops, pop = [], [], [], []
    for _, g in ratings_b.groupby("userId"):
        g = g.sort_values("timestamp")
        g = g[g["movieId"].isin(by_id.index)]
        if len(g) < n + 20:
            continue
        profile, rest = g.iloc[:n], g.iloc[n:]
        relevant = set(rest[rest["rating"] >= 4]["movieId"].map(by_id))
        if not relevant:
            continue
        s = np.nan_to_num(rec.score(profile["movieId"].map(by_id).to_numpy(), profile["rating"].to_numpy()), nan=-1e9)
        top = np.argsort(-s)[:10]
        hits = [t in relevant for t in top]
        ndcg.append(dcg(hits) / dcg([1] * min(10, len(relevant))))
        prec.append(sum(hits) / 10)
        tops.append(set(top))
        pop.append(rec.n[top].mean())
    overlap = np.mean([len(tops[i] & tops[j]) / 10 for i in range(len(tops)) for j in range(i + 1, min(len(tops), i + 15))])
    return round(float(np.mean(ndcg)), 4), round(float(np.mean(prec)), 4), round(float(overlap), 3), int(np.mean(pop)), len(ndcg)


def main():
    ratings = pd.read_csv(ROOT / "data" / "processed" / "ratings_clean.csv")
    kb = KnowledgeBase.from_ontology(ROOT / "ontology" / "movierec.owl")
    users = np.sort(ratings["userId"].unique())
    np.random.default_rng(0).shuffle(users)
    group_a, group_b = set(users[:305]), set(users[305:])
    ratings_a = ratings[ratings["userId"].isin(group_a)]
    ratings_b = ratings[ratings["userId"].isin(group_b)]
    catalog = load_catalog(ROOT, ratings_a)
    by_id = catalog.set_index("movieId")["movie_idx"]
    rows = []
    for name, (weights, power) in CONFIGS.items():
        for n in (5, 10, 20):
            rows.append((name, n) + run(kb, catalog, ratings_a, ratings_b, by_id, n, weights, power))
            print(rows[-1], flush=True)
    out = pd.DataFrame(rows, columns=["configuration", "notes_du_profil", "ndcg10", "precision10",
                                      "chevauchement_top10", "popularite_moyenne", "n_utilisateurs"])
    out.to_csv(ROOT / "ml" / "models" / "cold_start_eval.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()

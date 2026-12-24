"""
Couverture des explications de l'application (J11).

    python -m ml.eval_explanations        (après  python -m ml.precompute_scores)

Pour chacun des 610 utilisateurs MovieLens, on prend les 10 films recommandés par le score hybride
(films déjà notés exclus), on génère les explications, puis on mesure :
  * la part des recommandations qui ont au moins une raison simple ;
  * le nombre moyen de raisons ;
  * la fréquence de chaque règle parmi les raisons affichées.
Résultat enregistré dans ml/models/explanations_coverage.csv.
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.catalog import load_catalog, load_ratings  # noqa: E402
from app.explanations import LABELS, AppExplainer, percentile  # noqa: E402
from app.recommend import ColdStartRecommender, MovieLensRecommender, top_k  # noqa: E402
from ml.knowledge import KnowledgeBase  # noqa: E402


def main(k=10):
    ratings = load_ratings(ROOT)
    catalog = load_catalog(ROOT, ratings)
    kb = KnowledgeBase.from_ontology(ROOT / "ontology" / "movierec.owl")
    cold = ColdStartRecommender(kb, catalog, ratings)
    explainer = AppExplainer(kb, catalog, cold)
    config = json.loads((ROOT / "ml" / "models" / "hybrid_config.json").read_text(encoding="utf-8"))
    dl = np.load(ROOT / "data" / "processed" / "dl_scores.npy")
    cand = np.load(ROOT / "data" / "processed" / "dl_scores_cand.npy")
    ml = MovieLensRecommender(kb, dl, cand, config["alpha_hybride"], config["variante_semantique"], config["mise_a_echelle"])

    by_id = catalog.set_index("movieId")["movie_idx"]
    grouped = {u: g for u, g in ratings.groupby("userId")}
    rules, n_reasons, total = Counter(), [], 0
    for u_idx, user_id in enumerate(kb.user_ids):
        g = grouped[int(user_id)]
        seen = [int(by_id[m]) for m in g["movieId"] if m in by_id.index]
        liked = [int(by_id[m]) for m in g[g["rating"] >= 4]["movieId"] if m in by_id.index]
        score = ml.ranking(u_idx, seen)
        full_dl = np.full(kb.n_movies, np.nan)
        full_dl[cand] = dl[u_idx]
        pct = percentile(full_dl, ~np.isnan(score))
        top = top_k(score, catalog, k)
        whys = explainer.explain_many(kb.user_prefs(u_idx), top["movie_idx"], pct, liked, uses_network=True)
        for w in whys.values():
            total += 1
            n_reasons.append(len(w.reasons))
            rules.update(n for n, _, _ in w.reasons)

    rows = [("recommandations_analysees", total), ("avec_au_moins_une_raison", round(float(np.mean([n > 0 for n in n_reasons])), 4)),
            ("raisons_par_recommandation", round(float(np.mean(n_reasons)), 3))]
    rows += [(f"regle_{name}", round(rules[name] / total, 4)) for name in LABELS]
    out = pd.DataFrame(rows, columns=["mesure", "valeur"])
    out.to_csv(ROOT / "ml" / "models" / "explanations_coverage.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()

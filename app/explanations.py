"""
MovieRec - Explications affichées dans l'application (J11). Aucune dépendance à Streamlit.

On réutilise les règles floues du J7 (ml/explain.py) et on ajoute une règle propre à l'application :
  coappreciation : des personnes qui ont aimé un film que VOUS avez aimé ont aussi aimé celui-ci
                   (degré = rampe sur la similarité cosinus entre les deux films, 0,25 -> 0,50).
Chaque raison a un degré de vérité entre 0 et 1 ; au plus 3 raisons, les plus fortes d'abord (seuil 0,5).

Percentile « modèle » :
  * utilisateur MovieLens : rang du film parmi les films non vus, d'après le score du réseau NCF ;
  * nouveau profil : le réseau ne le connaît pas ; on utilise le rang du score final du moteur de
    démarrage à froid, et l'explication ne parle jamais du réseau de neurones.
"""
from dataclasses import dataclass, field

import numpy as np

from ml.explain import MAX_REASONS, PRIORITY, THRESHOLD, Explainer, ramp

CO_LOW, CO_HIGH = 0.25, 0.50
ORDER = PRIORITY[:2] + ("coappreciation",) + PRIORITY[2:]

LABELS = {
    "genre_favori": "Genre favori",
    "coappreciation": "Aimé avec vos films",
    "films_similaires": "Films proches",
    "genre_modere": "Genre apprécié",
    "decouverte": "Découverte",
    "modele_dl": "Choix du modèle",
    "populaire": "Populaire",
}


@dataclass
class Why:
    text: str
    reasons: list = field(default_factory=list)     # [(nom, degré, phrase)]
    degrees: dict = field(default_factory=dict)     # degré de chaque règle (même celles sous le seuil)

    @property
    def labels(self):
        return [LABELS[n] for n, _, _ in self.reasons]


def percentile(values, ok):
    """Rang (0 à 1) de chaque film parmi les films `ok` (les autres : 0)."""
    values = np.asarray(values, dtype=float)
    out = np.zeros(len(values))
    idx = np.flatnonzero(ok & np.isfinite(values))
    if len(idx):
        order = values[idx].argsort().argsort()
        out[idx] = order / max(len(idx) - 1, 1)
    return out


class AppExplainer:
    def __init__(self, kb, catalog, cold):
        """cold : ColdStartRecommender (fournit la matrice de similarité entre films et les statistiques)."""
        n = np.zeros(kb.n_movies)
        mean = np.zeros(kb.n_movies)
        n[catalog["movie_idx"]] = catalog["n_ratings"].to_numpy()
        mean[catalog["movie_idx"]] = catalog["mean_rating"].fillna(0).to_numpy()
        self.kb, self.cold = kb, cold
        self.base = Explainer(kb, n, mean)

    def _co(self, movie_idx, liked):
        """(degré, film aimé le plus proche) pour la règle de co-appréciation."""
        liked = np.asarray([m for m in liked if m != movie_idx], dtype=int)
        if len(liked) == 0:
            return 0.0, None
        sims = (self.cold.X[liked] @ self.cold.X[movie_idx].T).toarray().ravel()
        best = int(sims.argmax())
        return ramp(sims[best], CO_LOW, CO_HIGH), int(liked[best])

    def explain(self, prefs, movie_idx, pct, liked, uses_network):
        degrees, detail = self.base.evaluate_rules(prefs, movie_idx, pct, liked)
        degrees["coappreciation"], near = self._co(movie_idx, liked)
        if not uses_network:                                     # nouveau profil : pas de règle sur le réseau
            degrees["modele_dl"] = 0.0
            degrees["decouverte"] = 0.0
        active = [(n, degrees[n]) for n in ORDER if degrees[n] >= THRESHOLD]
        active.sort(key=lambda r: -r[1])
        active = active[:MAX_REASONS]
        reasons = []
        for name, deg in active:
            if name == "coappreciation":
                sentence = f"des personnes qui ont aimé « {self.kb.title(near)} » ont aussi aimé ce film"
            elif name == "modele_dl" and not uses_network:
                continue
            else:
                sentence = self.base._sentence(name, detail.get(name), movie_idx)
            reasons.append((name, round(deg, 3), sentence))
        if reasons:
            text = "Recommandé car : " + " ; ".join(r[2] for r in reasons) + "."
        elif uses_network:
            text = "Recommandé surtout par le réseau de neurones (pas de raison simple à donner)."
        else:
            text = "Recommandé surtout par la qualité du film et sa proximité globale avec vos goûts."
        return Why(text, reasons, {n: round(d, 3) for n, d in degrees.items()})

    def explain_many(self, prefs, movie_indices, pct, liked, uses_network):
        return {int(m): self.explain(prefs, int(m), float(pct[int(m)]), liked, uses_network) for m in movie_indices}

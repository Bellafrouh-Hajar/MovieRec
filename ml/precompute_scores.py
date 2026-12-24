"""
Pré-calcule les scores du réseau NCF pour les 610 utilisateurs (J10).

    python -m ml.precompute_scores

Lit les 5 modèles finaux (graines 42 à 46, entraînés sur train + val), calcule le score de chaque film
candidat pour chaque utilisateur, fait la moyenne des 5 modèles et enregistre :
    data/processed/dl_scores.npy        (utilisateurs x candidats, float32)
    data/processed/dl_scores_cand.npy   (indices des films candidats)
L'application lit ces fichiers : elle n'a donc pas besoin de TensorFlow pour recommander.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main(root=ROOT):
    import keras
    from ml.ncf import load_resources, make_setup, score_all

    root = Path(root)
    res = load_resources(root)
    history = pd.concat([res["train"], res["val"]], ignore_index=True)       # comme pour les modèles finaux
    setup = make_setup(history, res["n_users"])
    config = json.loads((root / "ml" / "models" / "final_ranking_config.json").read_text(encoding="utf-8"))
    total = None
    for name in config["models"]:
        model = keras.models.load_model(root / "ml" / "models" / name, compile=False)
        scores = score_all(model, setup)
        total = scores if total is None else total + scores
        print(f"  {name} : ok")
    total = (total / len(config["models"])).astype("float32")
    out = root / "data" / "processed"
    np.save(out / "dl_scores.npy", total)
    np.save(out / "dl_scores_cand.npy", setup["cand"])
    print(f"Enregistré : {total.shape[0]} utilisateurs x {total.shape[1]} films -> {out / 'dl_scores.npy'}")


if __name__ == "__main__":
    main()

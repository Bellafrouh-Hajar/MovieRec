"""
MovieRec - Réentraînement des modèles finaux (J12).

    python -m ml.retrain                      # réentraîne les 5 modèles puis recalcule les scores
    python -m ml.retrain --dry-run            # affiche seulement ce qui serait fait
    python -m ml.retrain --seeds 42 43 --epochs 2 --no-precompute     # essai rapide

Ce que fait le script :
  1. lit `ml/models/final_ranking_config.json` (graines, nombre d'époques, caractéristiques) ;
  2. charge train + val (+ test avec --include-test) comme historique ;
  3. sauvegarde les anciens modèles dans `ml/models/backup_AAAAMMJJ_HHMMSS/` ;
  4. entraîne un modèle par graine avec `ml.ncf.train_model` (même code que le notebook 08) ;
  5. enregistre `ncf_final_seedXX.keras` et un journal `ml/models/retrain_log.json` ;
  6. relance `ml.precompute_scores` pour mettre à jour `data/processed/dl_scores.npy`.

Les modèles sont donc remplacés seulement après un entraînement réussi (écriture dans un
dossier temporaire, puis déplacement).
"""
import argparse
import json
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

CONFIG_NAME = "final_ranking_config.json"


def load_config(root):
    return json.loads((Path(root) / "ml" / "models" / CONFIG_NAME).read_text(encoding="utf-8"))


def model_name(seed):
    return f"ncf_final_seed{seed}.keras"


def make_plan(config, seeds=None, epochs=None):
    """Plan d'entraînement : graines, époques, noms de fichiers (sans rien exécuter)."""
    seeds = list(seeds) if seeds else list(config["seeds"])
    unknown = [s for s in seeds if model_name(s) not in config["models"]]
    if unknown:
        raise ValueError(f"Graines absentes de {CONFIG_NAME} : {unknown}. Connues : {config['seeds']}")
    return {
        "seeds": seeds,
        "epochs": int(epochs if epochs else config["epochs"]),
        "use_features": bool(config.get("use_features", True)),
        "files": [model_name(s) for s in seeds],
    }


def backup_models(models_dir, files):
    """Copie les modèles existants dans un dossier daté. Retourne ce dossier (ou None s'il n'y avait rien)."""
    models_dir = Path(models_dir)
    existing = [models_dir / f for f in files if (models_dir / f).exists()]
    if not existing:
        return None
    dest = models_dir / f"backup_{datetime.now():%Y%m%d_%H%M%S}"
    dest.mkdir()
    for path in existing:
        shutil.copy2(path, dest / path.name)
    return dest


def train_and_save(resources, history, plan, out_dir):
    """Entraîne un modèle par graine, les enregistre dans `out_dir`. Retourne le journal par graine."""
    from ml.ncf import make_setup, train_model

    setup = make_setup(history, resources["n_users"])
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    journal = []
    for seed in plan["seeds"]:
        start = time.time()
        model = train_model(resources, history, setup, seed, plan["epochs"], plan["use_features"])
        model.save(out_dir / model_name(seed))
        journal.append({"seed": seed, "file": model_name(seed), "seconds": round(time.time() - start, 1)})
        print(f"  graine {seed} : {model_name(seed)} ({journal[-1]['seconds']} s)")
    return journal


def retrain(root=ROOT, seeds=None, epochs=None, backup=True, precompute=True, include_test=False, dry_run=False):
    root = Path(root)
    models_dir = root / "ml" / "models"
    config = load_config(root)
    plan = make_plan(config, seeds, epochs)
    print(f"Plan : graines {plan['seeds']}, {plan['epochs']} époques, caractéristiques={plan['use_features']}")
    if dry_run:
        print("Mode --dry-run : rien n'a été entraîné ni modifié.")
        return plan

    from ml.ncf import load_resources
    resources = load_resources(root)
    parts = [resources["train"], resources["val"]] + ([resources["test"]] if include_test else [])
    history = pd.concat(parts, ignore_index=True)
    print(f"Historique : {len(history)} notes ({'train+val+test' if include_test else 'train+val'})")

    tmp = models_dir / "_retrain_tmp"
    if tmp.exists():
        shutil.rmtree(tmp)
    journal = train_and_save(resources, history, plan, tmp)          # un échec ici laisse les anciens modèles intacts

    saved = backup_models(models_dir, plan["files"]) if backup else None
    for item in journal:
        shutil.move(str(tmp / item["file"]), str(models_dir / item["file"]))
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"Modèles remplacés. Sauvegarde des anciens : {saved if saved else 'aucune'}")

    log = {"date": datetime.now().isoformat(timespec="seconds"), "notes": int(len(history)),
           "include_test": include_test, "epochs": plan["epochs"], "models": journal,
           "backup": saved.name if saved else None}
    (models_dir / "retrain_log.json").write_text(json.dumps(log, indent=2, ensure_ascii=False), encoding="utf-8")

    if precompute:
        from ml import precompute_scores
        precompute_scores.main(root)
    else:
        print("Scores non recalculés (--no-precompute) : lancez `python -m ml.precompute_scores`.")
    return plan


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Réentraîne les modèles NCF finaux de MovieRec.")
    p.add_argument("--seeds", nargs="+", type=int, help="graines à réentraîner (défaut : toutes celles de la config)")
    p.add_argument("--epochs", type=int, help="nombre d'époques (défaut : valeur de la config)")
    p.add_argument("--no-backup", action="store_true", help="ne pas sauvegarder les anciens modèles")
    p.add_argument("--no-precompute", action="store_true", help="ne pas recalculer dl_scores.npy")
    p.add_argument("--include-test", action="store_true",
                   help="ajoute le jeu de test à l'historique (déploiement final ; les évaluations ne sont plus valables)")
    p.add_argument("--dry-run", action="store_true", help="afficher le plan sans rien exécuter")
    return p.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    retrain(ROOT, a.seeds, a.epochs, backup=not a.no_backup, precompute=not a.no_precompute,
            include_test=a.include_test, dry_run=a.dry_run)


if __name__ == "__main__":
    main()

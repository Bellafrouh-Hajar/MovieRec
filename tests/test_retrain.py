"""Tests du script de réentraînement (J12) : plan, sauvegarde, et un mini-entraînement sur données fictives."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ml import retrain  # noqa: E402

CONFIG = {"epochs": 8, "use_features": True, "seeds": [42, 43],
          "models": ["ncf_final_seed42.keras", "ncf_final_seed43.keras"]}


def test_plan_uses_config_by_default():
    plan = retrain.make_plan(CONFIG)
    assert plan["seeds"] == [42, 43] and plan["epochs"] == 8
    assert plan["files"] == ["ncf_final_seed42.keras", "ncf_final_seed43.keras"]


def test_plan_overrides_and_rejects_unknown_seed():
    plan = retrain.make_plan(CONFIG, seeds=[43], epochs=2)
    assert plan["seeds"] == [43] and plan["epochs"] == 2
    with pytest.raises(ValueError):
        retrain.make_plan(CONFIG, seeds=[99])


def test_parse_args():
    a = retrain.parse_args(["--seeds", "42", "--epochs", "1", "--dry-run", "--no-precompute"])
    assert a.seeds == [42] and a.epochs == 1 and a.dry_run and a.no_precompute and not a.include_test


def test_backup_copies_only_existing_files(tmp_path):
    (tmp_path / "ncf_final_seed42.keras").write_bytes(b"ancien")
    dest = retrain.backup_models(tmp_path, ["ncf_final_seed42.keras", "ncf_final_seed43.keras"])
    assert (dest / "ncf_final_seed42.keras").read_bytes() == b"ancien"
    assert not (dest / "ncf_final_seed43.keras").exists()
    vide = tmp_path / "vide"
    vide.mkdir()
    assert retrain.backup_models(vide, ["x.keras"]) is None


def test_dry_run_changes_nothing(tmp_path):
    models = tmp_path / "ml" / "models"
    models.mkdir(parents=True)
    (models / "final_ranking_config.json").write_text(json.dumps(CONFIG), encoding="utf-8")
    plan = retrain.retrain(tmp_path, dry_run=True)
    assert plan["seeds"] == [42, 43]
    assert sorted(p.name for p in models.iterdir()) == ["final_ranking_config.json"]


def test_mini_training_saves_models(tmp_path):
    pytest.importorskip("keras")
    n_users, n_movies = 6, 12
    rng = np.random.default_rng(0)
    pairs = {(int(u), int(m)) for u, m in zip(rng.integers(0, n_users, 60), rng.integers(0, n_movies, 60))}
    history = pd.DataFrame(sorted(pairs), columns=["user_idx", "movie_idx"])
    resources = {"n_users": n_users, "n_movies": n_movies,
                 "features": rng.random((n_movies, 3)).astype("float32")}
    plan = retrain.make_plan(CONFIG, seeds=[42], epochs=1)
    journal = retrain.train_and_save(resources, history, plan, tmp_path / "out")
    assert journal[0]["file"] == "ncf_final_seed42.keras"
    assert (tmp_path / "out" / "ncf_final_seed42.keras").stat().st_size > 0

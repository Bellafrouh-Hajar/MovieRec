"""
MovieRec - Profils des utilisateurs de l'application (J9).

Un profil = un prénom, des genres préférés (questionnaire de démarrage) et des notes de films.
Tout est enregistré dans un fichier JSON local (data/user_profiles.json, non versionné),
écrit de façon sûre (fichier temporaire puis remplacement) pour ne jamais le corrompre.
Aucune dépendance à Streamlit : les fonctions sont testables seules.
"""
import json
import os
import tempfile
import uuid
from datetime import datetime
from pathlib import Path

MIN_RATING, MAX_RATING = 0.5, 5.0
LIKE_THRESHOLD = 4.0           # un film est « aimé » à partir de cette note (comme dans l'ontologie)
MIN_RATINGS_FOR_RECO = 5       # nombre de notes conseillé avant de recommander


def default_path(root):
    return Path(root) / "data" / "user_profiles.json"


class ProfileStore:
    def __init__(self, path):
        self.path = Path(path)

    # ---------------------------------------------------------------- fichier
    def _read(self):
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = {}
        data.setdefault("profiles", {})
        return data

    def _write(self, data):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=1)
            os.replace(tmp, self.path)
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)

    # ---------------------------------------------------------------- profils
    def list_profiles(self):
        """[(profile_id, name)] du plus récent au plus ancien."""
        items = self._read()["profiles"].items()
        return [(pid, p["name"]) for pid, p in sorted(items, key=lambda kv: kv[1]["created"], reverse=True)]

    def create(self, name):
        name = " ".join(str(name).split())
        if not name:
            raise ValueError("Le prénom ne peut pas être vide.")
        if len(name) > 40:
            raise ValueError("Le prénom est trop long (40 caractères au plus).")
        data = self._read()
        if any(p["name"].lower() == name.lower() for p in data["profiles"].values()):
            raise ValueError(f"Le profil « {name} » existe déjà.")
        pid = uuid.uuid4().hex[:8]
        data["profiles"][pid] = {"name": name, "created": datetime.now().isoformat(),
                                 "fav_genres": [], "ratings": {}}
        self._write(data)
        return pid

    def get(self, pid):
        profile = self._read()["profiles"].get(pid)
        if profile is None:
            raise KeyError(pid)
        return profile

    def exists(self, pid):
        return pid in self._read()["profiles"]

    def delete(self, pid):
        data = self._read()
        data["profiles"].pop(pid, None)
        self._write(data)

    # ---------------------------------------------------------------- genres
    def set_fav_genres(self, pid, genres):
        data = self._read()
        data["profiles"][pid]["fav_genres"] = sorted(set(genres))
        self._write(data)

    # ---------------------------------------------------------------- notes
    def rate(self, pid, movie_id, rating):
        rating = float(rating)
        if not MIN_RATING <= rating <= MAX_RATING or (rating * 2) % 1:
            raise ValueError("La note doit être comprise entre 0,5 et 5, par pas de 0,5.")
        data = self._read()
        data["profiles"][pid]["ratings"][str(int(movie_id))] = rating
        self._write(data)

    def unrate(self, pid, movie_id):
        data = self._read()
        data["profiles"][pid]["ratings"].pop(str(int(movie_id)), None)
        self._write(data)

    def ratings(self, pid):
        """{movieId: note}"""
        return {int(k): float(v) for k, v in self.get(pid)["ratings"].items()}


def min_films_for(n_ratings):
    """Seuil de films par genre : plus souple pour un profil de démarrage (peu de notes)."""
    return 2 if n_ratings < 20 else 3


def summary(ratings):
    """(nombre de notes, note moyenne ou None, nombre de films aimés)."""
    if not ratings:
        return 0, None, 0
    values = list(ratings.values())
    return len(values), sum(values) / len(values), sum(v >= LIKE_THRESHOLD for v in values)

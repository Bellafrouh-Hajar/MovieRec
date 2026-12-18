"""Télécharge et extrait MovieLens Latest Small dans data/original/.

Usage (depuis la racine du projet) :
    python scripts/download_data.py            # télécharge si les fichiers sont absents
    python scripts/download_data.py --force    # retélécharge et remplace

Les fichiers originaux ne sont jamais modifiés par les notebooks.
"""
import argparse
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

DEFAULT_URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
REQUIRED_FILES = ["movies.csv", "ratings.csv", "tags.csv", "links.csv"]
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DEST = PROJECT_ROOT / "data" / "original"


def is_complete(target: Path) -> bool:
    """Vérifie que tous les fichiers attendus sont présents."""
    return all((target / name).is_file() for name in REQUIRED_FILES)


def main() -> int:
    parser = argparse.ArgumentParser(description="Télécharge MovieLens Latest Small.")
    parser.add_argument("--url", default=DEFAULT_URL, help="URL de l'archive zip (par défaut : GroupLens).")
    parser.add_argument("--dest", type=Path, default=DEFAULT_DEST, help="Dossier de destination.")
    parser.add_argument("--force", action="store_true", help="Retélécharge même si les fichiers existent.")
    args = parser.parse_args()

    destination = args.dest.resolve()
    target = destination / "ml-latest-small"

    if is_complete(target) and not args.force:
        print(f"Données déjà présentes dans {target}. Utilisez --force pour les remplacer.")
        return 0

    destination.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as temporary_dir:
        archive_path = Path(temporary_dir) / "ml-latest-small.zip"
        print(f"Téléchargement : {args.url}")
        try:
            urllib.request.urlretrieve(args.url, archive_path)
        except Exception as error:  # réseau, URL, droits d'écriture
            print(f"Échec du téléchargement : {error}", file=sys.stderr)
            return 1

        with zipfile.ZipFile(archive_path) as archive:
            # Sécurité : refuser tout fichier qui sortirait du dossier de destination
            for member in archive.namelist():
                if destination not in (destination / member).resolve().parents:
                    print(f"Archive refusée (chemin suspect) : {member}", file=sys.stderr)
                    return 1
            archive.extractall(destination)

    if not is_complete(target):
        print(f"Extraction incomplète : fichiers attendus {REQUIRED_FILES} dans {target}", file=sys.stderr)
        return 1

    print(f"Données prêtes dans {target}")
    print("Citation : F. M. Harper and J. A. Konstan, The MovieLens Datasets: History and Context, "
          "ACM TiiS 5(4), 19:1-19:19 (2015).")
    return 0


if __name__ == "__main__":
    sys.exit(main())

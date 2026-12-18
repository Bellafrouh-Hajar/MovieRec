"""Vérifie rapidement que Java et PySpark fonctionnent et que les données originales sont lisibles.

Usage (depuis la racine du projet) :
    python scripts/check_spark_env.py
"""
import sys
from pathlib import Path

from pyspark.sql import SparkSession

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "original" / "ml-latest-small"


def main() -> int:
    if not (DATA_DIR / "movies.csv").is_file():
        print("movies.csv introuvable : exécutez d'abord python scripts/download_data.py", file=sys.stderr)
        return 1

    spark = SparkSession.builder.appName("MovieRec_EnvCheck").master("local[*]").getOrCreate()
    try:
        print("Spark démarré. Version :", spark.version)
        movies = spark.read.csv((DATA_DIR / "movies.csv").as_posix(), header=True, inferSchema=True)
        ratings = spark.read.csv((DATA_DIR / "ratings.csv").as_posix(), header=True, inferSchema=True)
        print("Nombre de films :", movies.count())
        print("Nombre d'évaluations :", ratings.count())
        movies.show(5, truncate=False)
    finally:
        spark.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Point d'entrée principal du Projet 3 :
Reconnaissance automatique des documents et détection de falsifications.
Exécute séquentiellement les 6 étapes du cahier des charges + la visualisation optionnelle.

Usage :
    python main.py                  # Détecte automatiquement une base personnalisée ou génère la base synthétique
    python main.py --skip-generate  # Force l'utilisation des images déjà présentes dans data/original et data/forged
    python main.py --force-generate # Force la régénération de la base synthétique
"""

import argparse

from src.config import FORGED_DIR, METADATA_PATH, ORIGINAL_DIR
from src.evaluate import generate_comparison_report
from src.features import extract_all_features
from src.generate_dataset import build_metadata_from_folders, generate_dataset
from src.train_dl import train_deep_learning
from src.train_ml import train_classical_ml
from src.visualize_tampering import visualize_suspicious_zones


def _has_custom_dataset() -> bool:
    """Détecte si l'utilisateur a placé ses propres images dans data/original et data/forged."""
    if not ORIGINAL_DIR.exists() or not FORGED_DIR.exists():
        return False
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    orig_files = [p for p in ORIGINAL_DIR.iterdir() if p.is_file() and p.suffix.lower() in exts]
    forged_files = [p for p in FORGED_DIR.iterdir() if p.is_file() and p.suffix.lower() in exts]
    if not orig_files or not forged_files:
        return False
    # Si metadata.csv est absent ou si des fichiers ne suivent pas le nommage synthétique doc_XXX_orig.jpg
    if not METADATA_PATH.exists():
        return True
    return any(not (p.name.startswith("doc_") and p.name.endswith("_orig.jpg")) for p in orig_files)


def main(skip_generate: bool = False, force_generate: bool = False) -> None:
    """Lance le pipeline complet de bout en bout."""
    use_existing = skip_generate or (not force_generate and _has_custom_dataset())

    if use_existing:
        print("=== Étape 1-3 : Indexation de votre base existante (data/original & data/forged) ===")
        build_metadata_from_folders()
    else:
        # Étapes 1 à 3 : constitution de la base (originaux + falsifications artificielles)
        print("=== Étape 1-3 : Génération de la base de documents (originaux & falsifiés) ===")
        generate_dataset()

    # Étape 4 : extraction des 4 familles de caractéristiques (Texture, Contours, Histogrammes, Fourier)
    print("\n=== Étape 4 : Extraction des caractéristiques (Texture, Contours, Histogrammes, Fourier) ===")
    extract_all_features()

    # Étape 5a : entraînement et évaluation des modèles de Machine Learning classique
    print("\n=== Étape 5a : Entraînement Machine Learning classique (SVM & Random Forest) ===")
    train_classical_ml()

    # Étape 5b : entraînement et évaluation des modèles de Deep Learning
    print("\n=== Étape 5b : Entraînement Deep Learning (CNN & ResNet-18 Transfer Learning) ===")
    train_deep_learning()

    # Étape 6 : génération du tableau comparatif et des courbes ROC / matrices de confusion
    print("\n=== Étape 6 : Évaluation et comparaison globale ===")
    generate_comparison_report()

    # Livrable optionnel : cartes des zones suspectes (ELA & Grad-CAM)
    if not use_existing:
        print("\n=== Optionnel : Visualisation des zones suspectes (ELA & Grad-CAM) ===")
        visualize_suspicious_zones()

    print("\nPipeline complet terminé avec succès !")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pipeline Projet 3 : Détection de falsifications.")
    parser.add_argument(
        "--skip-generate",
        action="store_true",
        help="Ne pas régénérer data/ ; utilise les images déjà présentes dans data/original et data/forged.",
    )
    parser.add_argument(
        "--force-generate",
        action="store_true",
        help="Force la régénération de la base synthétique même si des images personnalisées sont présentes.",
    )
    args = parser.parse_args()
    main(skip_generate=args.skip_generate, force_generate=args.force_generate)

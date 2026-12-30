"""Point d'entrée principal du Projet 3 :
Reconnaissance automatique des documents et détection de falsifications.
Indexe la base présente dans data/original et data/forged, extrait les caractéristiques,
entraîne SVM, Random Forest, CNN et ResNet-18, puis génère le rapport comparatif.
"""

from src.evaluate import generate_comparison_report
from src.features import extract_all_features
from src.generate_dataset import build_metadata_from_folders
from src.train_dl import train_deep_learning
from src.train_ml import train_classical_ml


def main() -> None:
    """Lance le pipeline complet sur la base de données présente dans data/."""
    # Étape 1 : indexation des images présentes dans data/original et data/forged
    print("=== Étape 1 : Indexation de la base de données (data/original & data/forged) ===")
    build_metadata_from_folders()

    # Étape 2 : extraction des 4 familles de caractéristiques (Texture, Contours, Histogrammes, Fourier)
    print("\n=== Étape 2 : Extraction des caractéristiques (Texture, Contours, Histogrammes, Fourier) ===")
    extract_all_features()

    # Étape 3a : entraînement et évaluation des modèles de Machine Learning classique
    print("\n=== Étape 3a : Entraînement Machine Learning classique (SVM & Random Forest) ===")
    train_classical_ml()

    # Étape 3b : entraînement et évaluation des modèles de Deep Learning
    print("\n=== Étape 3b : Entraînement Deep Learning (CNN & ResNet-18 Transfer Learning) ===")
    train_deep_learning()

    # Étape 4 : génération du tableau comparatif et des courbes ROC / matrices de confusion
    print("\n=== Étape 4 : Évaluation et comparaison globale ===")
    generate_comparison_report()

    print("\nPipeline complet terminé avec succès !")


if __name__ == "__main__":
    main()

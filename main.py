"""Point d'entrée principal du Projet 3 :
Reconnaissance automatique des documents et détection de falsifications.
Conserve data/metadata.csv s'il existe déjà, extrait les caractéristiques,
entraîne SVM, Random Forest, CNN et ResNet-18, puis génère le rapport comparatif
et la visualisation des zones suspectes.
"""

from src.config import METADATA_PATH
from src.evaluate import generate_comparison_report
from src.features import extract_all_features
from src.generate_dataset import build_metadata_from_folders
from src.train_dl import train_deep_learning
from src.train_ml import train_classical_ml
from src.visualize_tampering import visualize_suspicious_zones


def main() -> None:
    """Lance le pipeline complet sur la base de données présente dans data/."""
    # Étape 1 : conserve metadata.csv s'il existe déjà, sinon indexe les dossiers
    print("=== Étape 1 : Vérification de la base de données (data/metadata.csv) ===")
    if METADATA_PATH.exists():
        print(f"[Dataset] Conservation du fichier existant -> {METADATA_PATH}")
    else:
        build_metadata_from_folders()

    # Étape 2 : extraction des caractéristiques (forensiques natives + 4 familles)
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

    # Optionnel : visualisation des zones suspectes (ELA & Grad-CAM vs masque réel)
    print("\n=== Optionnel : Visualisation des zones suspectes (ELA & Grad-CAM) ===")
    visualize_suspicious_zones()

    print("\nPipeline complet terminé avec succès !")


if __name__ == "__main__":
    main()

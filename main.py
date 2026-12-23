"""Point d'entrée principal du Projet 3 :
Reconnaissance automatique des documents et détection de falsifications.
"""

from src.evaluate import generate_comparison_report
from src.features import extract_all_features
from src.generate_dataset import generate_dataset
from src.train_dl import train_deep_learning
from src.train_ml import train_classical_ml
from src.visualize_tampering import visualize_suspicious_zones


def main() -> None:
    print("=== Étape 1-3 : Génération de la base de documents (originaux & falsifiés) ===")
    generate_dataset()

    print("\n=== Étape 4 : Extraction des caractéristiques (Texture, Contours, Histogrammes, Fourier) ===")
    extract_all_features()

    print("\n=== Étape 5a : Entraînement Machine Learning classique (SVM & Random Forest) ===")
    train_classical_ml()

    print("\n=== Étape 5b : Entraînement Deep Learning (CNN & ResNet-18 Transfer Learning) ===")
    train_deep_learning()

    print("\n=== Étape 6 : Évaluation et comparaison globale ===")
    generate_comparison_report()

    print("\n=== Optionnel : Visualisation des zones suspectes (ELA & Grad-CAM) ===")
    visualize_suspicious_zones()

    print("\nPipeline complet terminé avec succès !")


if __name__ == "__main__":
    main()

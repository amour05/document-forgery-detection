"""Configuration centrale du projet (chemins des dossiers et hyperparamètres)."""

from pathlib import Path

# Répertoire racine du projet (parent du dossier src/)
BASE_DIR = Path(__file__).resolve().parent.parent

# Dossiers des données (images originales, falsifiées, masques et index CSV)
DATA_DIR = BASE_DIR / "data"
ORIGINAL_DIR = DATA_DIR / "original"
FORGED_DIR = DATA_DIR / "forged"
MASKS_DIR = DATA_DIR / "masks"
METADATA_PATH = DATA_DIR / "metadata.csv"

# Dossiers des résultats (caractéristiques extraites, modèles, graphiques, visualisations)
OUTPUT_DIR = BASE_DIR / "outputs"
FEATURES_PATH = OUTPUT_DIR / "features.csv"
MODELS_DIR = OUTPUT_DIR / "models"
PLOTS_DIR = OUTPUT_DIR / "plots"
VIS_DIR = OUTPUT_DIR / "visualizations"

# Paramètres du jeu de données et du prétraitement
NUM_ORIGINALS = 140  # 140 originaux + 140 falsifiés = 280 images (plage demandée : 200-300)
DOC_WIDTH = 512      # Largeur standardisée des documents (pixels)
DOC_HEIGHT = 512     # Hauteur standardisée des documents (pixels)
DL_IMG_SIZE = 224    # Taille d'entrée attendue par CNN et ResNet-18 (224x224)
RANDOM_SEED = 42     # Graine aléatoire pour rendre les résultats reproductibles


def ensure_dirs() -> None:
    """Crée tous les répertoires de données et de sorties s'ils n'existent pas encore."""
    for d in [
        DATA_DIR,
        ORIGINAL_DIR,
        FORGED_DIR,
        MASKS_DIR,
        OUTPUT_DIR,
        MODELS_DIR,
        PLOTS_DIR,
        VIS_DIR,
    ]:
        # parents=True crée les dossiers parents manquants ; exist_ok=True évite une erreur si déjà créés
        d.mkdir(parents=True, exist_ok=True)

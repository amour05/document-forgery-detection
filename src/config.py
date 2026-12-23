from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
ORIGINAL_DIR = DATA_DIR / "original"
FORGED_DIR = DATA_DIR / "forged"
MASKS_DIR = DATA_DIR / "masks"
METADATA_PATH = DATA_DIR / "metadata.csv"

OUTPUT_DIR = BASE_DIR / "outputs"
FEATURES_PATH = OUTPUT_DIR / "features.csv"
MODELS_DIR = OUTPUT_DIR / "models"
PLOTS_DIR = OUTPUT_DIR / "plots"
VIS_DIR = OUTPUT_DIR / "visualizations"

NUM_ORIGINALS = 140  # 140 originaux + 140 falsifiés = 280 images (dans la plage 200-300)
DOC_WIDTH = 512
DOC_HEIGHT = 512
DL_IMG_SIZE = 224
RANDOM_SEED = 42


def ensure_dirs() -> None:
    """Crée les répertoires de données et de sorties s'ils n'existent pas."""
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
        d.mkdir(parents=True, exist_ok=True)

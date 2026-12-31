"""Script d'inférence pour tester un document avec les 4 modèles entraînés
(SVM, Random Forest, CNN, ResNet-18) et générer une carte des zones suspectes.

Usage :
    .venv\\Scripts\\python.exe predict.py chemin/vers/document.jpg
"""

import argparse
import json
import pickle
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision import transforms

from src.config import DL_IMG_SIZE, FEATURES_PATH, MODELS_DIR, VIS_DIR
from src.normalize import normalize_image
from src.features import extract_image_features
from src.train_dl import SimpleCNN, _build_resnet18, make_forensic_rgb
from src.visualize_tampering import compute_ela_map, compute_resnet_gradcam


def predict_document(image_path: Path, save_vis: bool = True) -> dict:
    """Analyse une image de document et affiche la prédiction des 4 modèles."""
    if not image_path.exists():
        raise FileNotFoundError(f"Image introuvable : {image_path}")

    # Même ré-encodage qu'à l'entraînement ; le nom du fichier est conservé pour la carte
    with tempfile.TemporaryDirectory() as tmp:
        normalized = normalize_image(image_path, Path(tmp) / f"{image_path.stem}.jpg")
        return _predict_normalized(normalized, save_vis)


def _predict_normalized(image_path: Path, save_vis: bool) -> dict:
    """Applique les quatre modèles à une image déjà normalisée."""
    # Utilise le GPU s'il est disponible, sinon le CPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Extraction des caractéristiques dans le même ordre de colonnes qu'à l'entraînement
    feats = extract_image_features(image_path)
    cols_file = MODELS_DIR / "feature_columns.json"
    if cols_file.exists():
        cols = json.loads(cols_file.read_text(encoding="utf-8"))
    elif FEATURES_PATH.exists():
        cols = [c for c in pd.read_csv(FEATURES_PATH, nrows=1).columns if c.startswith(("for_", "tex_", "cnt_", "hist_", "fft_"))]
    else:
        cols = list(feats.keys())
    # Vecteur ligne (1, nb_caractéristiques) pour l'entrée de scikit-learn
    X = np.array([[feats[c] for c in cols]], dtype=np.float64)

    results = {}
    print(f"\n=== Analyse du document : {image_path.name} ===")

    # 2. Prédictions des modèles de Machine Learning classique (SVM & Random Forest)
    for label, fname in [("SVM", "svm_pipeline.pkl"), ("Random Forest", "rf_model.pkl")]:
        model_path = MODELS_DIR / fname
        if model_path.exists():
            with open(model_path, "rb") as f:
                clf = pickle.load(f)
            # Probabilité de la classe 1 (falsifié)
            prob = float(clf.predict_proba(X)[0, 1])
            results[label] = prob
            verdict = "FALSIFIÉ" if prob >= 0.5 else "ORIGINAL"
            print(f"  - {label:28s} : {verdict:8s} (probabilité falsification = {prob:.1%})")

    # 3. Prétraitement forensique 3 canaux (ELA, Passe-haut, Gris) et prédictions DL
    tfm = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    img = Image.open(image_path).convert("RGB")
    forensic_img = make_forensic_rgb(image_path, DL_IMG_SIZE)
    x_tensor = tfm(forensic_img).unsqueeze(0).to(device)  # Tenseur (1, 3, 224, 224)

    resnet_model = None
    for label, builder, fname in [
        ("CNN", SimpleCNN, "cnn_best.pt"),
        ("ResNet18 (Transfer Learning)", _build_resnet18, "resnet18_best.pt"),
    ]:
        ckpt = MODELS_DIR / fname
        if ckpt.exists():
            net = builder().to(device)
            net.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
            net.eval()
            with torch.no_grad():
                prob = float(torch.sigmoid(net(x_tensor).view(-1)).item())
            results[label] = prob
            verdict = "FALSIFIÉ" if prob >= 0.5 else "ORIGINAL"
            print(f"  - {label:28s} : {verdict:8s} (probabilité falsification = {prob:.1%})")
            if "ResNet18" in label:
                resnet_model = net

    # 4. Génération de la planche visuelle des zones suspectes (ELA + Grad-CAM)
    if save_vis and resnet_model is not None:
        VIS_DIR.mkdir(parents=True, exist_ok=True)
        img_rgb = np.array(img)
        ela = compute_ela_map(image_path)
        gradcam = compute_resnet_gradcam(resnet_model, image_path, device)

        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        axes[0].imshow(img_rgb)
        axes[0].set_title("Document analysé")
        axes[0].axis("off")

        axes[1].imshow(img_rgb)
        axes[1].imshow(ela, cmap="jet", alpha=0.55)
        axes[1].set_title("Carte ELA (compression)")
        axes[1].axis("off")

        axes[2].imshow(img_rgb)
        axes[2].imshow(gradcam, cmap="inferno", alpha=0.55)
        axes[2].set_title("Grad-CAM (ResNet-18)")
        axes[2].axis("off")

        out_path = VIS_DIR / f"predict_{image_path.stem}.png"
        plt.tight_layout()
        plt.savefig(out_path, dpi=150)
        plt.close()
        print(f"\nCarte des zones suspectes sauvegardée -> {out_path}")

    return results


def main() -> None:
    """Parse les arguments de la ligne de commande et lance l'analyse."""
    parser = argparse.ArgumentParser(description="Tester un document avec les modèles entraînés.")
    parser.add_argument("image", type=Path, help="Chemin vers l'image du document (JPG/PNG).")
    parser.add_argument("--no-vis", action="store_true", help="Ne pas générer l'image ELA/Grad-CAM.")
    args = parser.parse_args()
    predict_document(args.image, save_vis=not args.no_vis)


if __name__ == "__main__":
    main()

"""Visualisation des zones suspectes (ELA & Grad-CAM) sur les documents falsifiés."""

import io
from pathlib import Path
from typing import Optional

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision import transforms

from src.config import BASE_DIR, DL_IMG_SIZE, METADATA_PATH, MODELS_DIR, VIS_DIR, ensure_dirs
from src.train_dl import _build_resnet18, make_forensic_rgb


def compute_ela_map(image_path: Path, quality: int = 90) -> np.ndarray:
    """Calcule la carte Error Level Analysis (ELA) pour repérer les re-compressions locales."""
    # Ouvre l'image originale en RVB
    orig = Image.open(image_path).convert("RGB")
    # Ré-enregistre l'image en mémoire avec une qualité JPEG connue
    buf = io.BytesIO()
    orig.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    resaved = Image.open(buf).convert("RGB")

    # Calcule la différence absolue pixel par pixel (les zones modifiées ont souvent un écart différent)
    diff = np.abs(np.array(orig, dtype=np.float32) - np.array(resaved, dtype=np.float32))
    # Moyenne sur les 3 canaux R, V, B puis normalisation entre 0 et 1
    ela = np.mean(diff, axis=2)
    ela = ela / (np.max(ela) + 1e-8)
    return ela


def compute_resnet_gradcam(model: torch.nn.Module, img_path: Path, device: torch.device) -> np.ndarray:
    """Calcule une carte Grad-CAM sur la dernière couche convolutive de ResNet-18."""
    activations: Optional[torch.Tensor] = None
    gradients: Optional[torch.Tensor] = None

    # Hook avant : capture les cartes d'activation de layer4 lors du passage avant
    def fwd_hook(_module, _inp, out):
        nonlocal activations
        activations = out.detach()

    # Hook arrière : capture les gradients lors de la rétropropagation
    def bwd_hook(_module, _grad_in, grad_out):
        nonlocal gradients
        gradients = grad_out[0].detach()

    # Enregistre les hooks sur le dernier bloc convolutif de ResNet-18
    target_layer = model.layer4[-1]
    h1 = target_layer.register_forward_hook(fwd_hook)
    h2 = target_layer.register_full_backward_hook(bwd_hook)

    # Prétraitement forensique identique à celui de l'entraînement ResNet-18
    tfm = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    img = Image.open(img_path).convert("RGB")
    forensic_img = make_forensic_rgb(img_path, DL_IMG_SIZE)
    x = tfm(forensic_img).unsqueeze(0).to(device)

    # Passage avant + rétropropagation du score brut pour obtenir les gradients
    model.zero_grad()
    logit = model(x).squeeze()
    logit.backward()

    # Supprime les hooks pour ne pas fuiter de mémoire
    h1.remove()
    h2.remove()

    assert activations is not None and gradients is not None
    # Moyenne spatiale des gradients -> importance de chaque canal
    weights = gradients.mean(dim=(2, 3), keepdim=True)
    # Combinaison pondérée des activations + ReLU pour ne garder que les contributions positives
    cam = torch.relu((weights * activations).sum(dim=1)).squeeze(0).cpu().numpy()
    # Redimensionne la carte Grad-CAM à la taille réelle de l'image et normalise [0, 1]
    cam = cv2.resize(cam, img.size)
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return cam


def visualize_suspicious_zones(metadata_path: Path = METADATA_PATH) -> None:
    """Génère une planche visuelle des zones suspectes (ELA + Grad-CAM vs masque réel)."""
    ensure_dirs()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Charge le modèle ResNet-18 entraîné
    model = _build_resnet18().to(device)
    ckpt = MODELS_DIR / "resnet18_best.pt"
    if not ckpt.exists():
        print("[Vis] Checkpoint ResNet18 introuvable, exécutez d'abord l'entraînement DL.")
        return
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    model.eval()

    # Filtre les documents falsifiés appartenant au jeu de test
    df = pd.read_csv(metadata_path)
    test_forged = df[(df["split"] == "test") & (df["label"] == 1)]

    # Sélectionne un exemple représentatif pour chacun des 4 types de falsification
    samples = []
    for t_type in ["text_modification", "region_replacement", "element_addition", "element_removal"]:
        sub = test_forged[test_forged["tamper_type"] == t_type]
        if not sub.empty:
            samples.append(sub.iloc[0])

    if not samples:
        print("[Vis] Aucun exemple falsifié trouvé dans le jeu de test.")
        return

    # Création d'une figure à N lignes et 4 colonnes (Image, ELA, Grad-CAM, Masque réel)
    fig, axes = plt.subplots(len(samples), 4, figsize=(14, 3.6 * len(samples)))
    if len(samples) == 1:
        axes = np.expand_dims(axes, axis=0)

    for row_idx, sample in enumerate(samples):
        img_path = BASE_DIR / str(sample["image_path"])
        mask_path = BASE_DIR / str(sample["mask_path"])
        img_rgb = np.array(Image.open(img_path).convert("RGB"))
        ela = compute_ela_map(img_path)
        gradcam = compute_resnet_gradcam(model, img_path, device)
        gt_mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

        # Redimensionne pour l'affichage Matplotlib (évite les pics RAM sur images 4K)
        disp_size = (640, 640)
        img_rgb = cv2.resize(img_rgb, disp_size, interpolation=cv2.INTER_AREA)
        ela = cv2.resize(ela, disp_size, interpolation=cv2.INTER_AREA)
        gradcam = cv2.resize(gradcam, disp_size, interpolation=cv2.INTER_AREA)
        gt_mask = cv2.resize(gt_mask, disp_size, interpolation=cv2.INTER_NEAREST)

        # Colonne 1 : document falsifié
        axes[row_idx, 0].imshow(img_rgb)
        axes[row_idx, 0].set_title(f"Falsifié ({sample['tamper_type']})")
        axes[row_idx, 0].axis("off")

        # Colonne 2 : superposition de la carte ELA
        axes[row_idx, 1].imshow(img_rgb)
        axes[row_idx, 1].imshow(ela, cmap="jet", alpha=0.55)
        axes[row_idx, 1].set_title("Carte ELA (compression)")
        axes[row_idx, 1].axis("off")

        # Colonne 3 : superposition de la carte Grad-CAM
        axes[row_idx, 2].imshow(img_rgb)
        axes[row_idx, 2].imshow(gradcam, cmap="inferno", alpha=0.55)
        axes[row_idx, 2].set_title("Grad-CAM (ResNet-18)")
        axes[row_idx, 2].axis("off")

        # Colonne 4 : masque binaire de vérité terrain
        axes[row_idx, 3].imshow(gt_mask, cmap="gray")
        axes[row_idx, 3].set_title("Masque réel de falsification")
        axes[row_idx, 3].axis("off")

    plt.suptitle("Visualisation des zones suspectes sur des documents falsifiés (Test)", fontsize=14)
    plt.tight_layout()
    out_file = VIS_DIR / "suspicious_zones_summary.png"
    plt.savefig(out_file, dpi=150)
    plt.close()
    print(f"[Vis] Planche de visualisation sauvegardée -> {out_file}")


if __name__ == "__main__":
    visualize_suspicious_zones()

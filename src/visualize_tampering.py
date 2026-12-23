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
from src.train_dl import _build_resnet18


def compute_ela_map(image_path: Path, quality: int = 90) -> np.ndarray:
    """Calcule la carte Error Level Analysis (ELA) pour repérer les re-compressions locales."""
    orig = Image.open(image_path).convert("RGB")
    buf = io.BytesIO()
    orig.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    resaved = Image.open(buf).convert("RGB")

    diff = np.abs(np.array(orig, dtype=np.float32) - np.array(resaved, dtype=np.float32))
    ela = np.mean(diff, axis=2)
    ela = ela / (np.max(ela) + 1e-8)
    return ela


def compute_resnet_gradcam(model: torch.nn.Module, img_path: Path, device: torch.device) -> np.ndarray:
    """Calcule une carte Grad-CAM sur la dernière couche convolutive de ResNet-18."""
    activations: Optional[torch.Tensor] = None
    gradients: Optional[torch.Tensor] = None

    def fwd_hook(_module, _inp, out):
        nonlocal activations
        activations = out.detach()

    def bwd_hook(_module, _grad_in, grad_out):
        nonlocal gradients
        gradients = grad_out[0].detach()

    target_layer = model.layer4[-1]
    h1 = target_layer.register_forward_hook(fwd_hook)
    h2 = target_layer.register_full_backward_hook(bwd_hook)

    tfm = transforms.Compose(
        [
            transforms.Resize((DL_IMG_SIZE, DL_IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    img = Image.open(img_path).convert("RGB")
    x = tfm(img).unsqueeze(0).to(device)

    model.zero_grad()
    logit = model(x).squeeze()
    logit.backward()

    h1.remove()
    h2.remove()

    assert activations is not None and gradients is not None
    weights = gradients.mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((weights * activations).sum(dim=1)).squeeze(0).cpu().numpy()
    cam = cv2.resize(cam, img.size)
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return cam


def visualize_suspicious_zones(metadata_path: Path = METADATA_PATH) -> None:
    """Génère des planches visuelles des zones suspectes (ELA + Grad-CAM vs masque réel)."""
    ensure_dirs()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _build_resnet18().to(device)
    ckpt = MODELS_DIR / "resnet18_best.pt"
    if not ckpt.exists():
        print("[Vis] Checkpoint ResNet18 introuvable, exécutez d'abord l'entraînement DL.")
        return
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    model.eval()

    df = pd.read_csv(metadata_path)
    test_forged = df[(df["split"] == "test") & (df["label"] == 1)]

    # Sélectionne un exemple par type de falsification
    samples = []
    for t_type in ["text_modification", "region_replacement", "element_addition", "element_removal"]:
        sub = test_forged[test_forged["tamper_type"] == t_type]
        if not sub.empty:
            samples.append(sub.iloc[0])

    if not samples:
        print("[Vis] Aucun exemple falsifié trouvé dans le jeu de test.")
        return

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

        axes[row_idx, 0].imshow(img_rgb)
        axes[row_idx, 0].set_title(f"Falsifié ({sample['tamper_type']})")
        axes[row_idx, 0].axis("off")

        axes[row_idx, 1].imshow(img_rgb)
        axes[row_idx, 1].imshow(ela, cmap="jet", alpha=0.55)
        axes[row_idx, 1].set_title("Carte ELA (compression)")
        axes[row_idx, 1].axis("off")

        axes[row_idx, 2].imshow(img_rgb)
        axes[row_idx, 2].imshow(gradcam, cmap="inferno", alpha=0.55)
        axes[row_idx, 2].set_title("Grad-CAM (ResNet-18)")
        axes[row_idx, 2].axis("off")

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

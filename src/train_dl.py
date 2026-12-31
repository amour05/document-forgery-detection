"""Entraînement et évaluation des modèles Deep Learning : CNN personnalisé et ResNet-18 (Transfer Learning).
Utilise une représentation forensique à 3 canaux (ELA max-poolé, résidu passe-haut max-poolé, structure)
calculée à la résolution native avant redimensionnement en 224x224 afin de préserver les micro-retouches.
"""

import io
import json
import random
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

from src.config import BASE_DIR, DL_IMG_SIZE, METADATA_PATH, MODELS_DIR, OUTPUT_DIR, PLOTS_DIR, RANDOM_SEED, ensure_dirs
from src.train_ml import compute_metrics


def _set_seed(seed: int = RANDOM_SEED) -> None:
    """Fixe les graines aléatoires Python, NumPy et PyTorch pour la reproductibilité."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_forensic_rgb(image_path: Path, target_size: int = DL_IMG_SIZE) -> Image.Image:
    """Construit une image 3 canaux (ELA, résidu passe-haut, niveaux de gris) préservant les pics locaux."""
    im = Image.open(image_path).convert("RGB")
    arr_u8 = np.array(im, dtype=np.uint8)

    # Canal 1 : ELA à la résolution native (Q=85) en uint8 pour limiter l'empreinte mémoire
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=85)
    buf.seek(0)
    resaved_u8 = np.array(Image.open(buf).convert("RGB"), dtype=np.uint8)
    ela = cv2.absdiff(arr_u8, resaved_u8).mean(axis=2, dtype=np.float32)
    ela_dil = cv2.dilate(ela, np.ones((7, 7), np.uint8))
    ela_u8 = np.clip(ela_dil * 12.0, 0, 255).astype(np.uint8)

    # Canal 2 : Résidu passe-haut (bruit local) + dilatation
    gray_u8 = cv2.cvtColor(arr_u8, cv2.COLOR_RGB2GRAY)
    hp = cv2.absdiff(gray_u8, cv2.medianBlur(gray_u8, 5)).astype(np.float32)
    hp_dil = cv2.dilate(hp, np.ones((7, 7), np.uint8))
    hp_u8 = np.clip(hp_dil * 8.0, 0, 255).astype(np.uint8)

    # Canal 3 : Structure du document en niveaux de gris
    ch_ela = cv2.resize(ela_u8, (target_size, target_size), interpolation=cv2.INTER_AREA)
    ch_hp = cv2.resize(hp_u8, (target_size, target_size), interpolation=cv2.INTER_AREA)
    ch_gray = cv2.resize(gray_u8, (target_size, target_size), interpolation=cv2.INTER_AREA)

    forensic = np.stack([ch_ela, ch_hp, ch_gray], axis=2)
    return Image.fromarray(forensic)


class DocumentDataset(Dataset):
    """Dataset PyTorch pré-calculant la représentation forensique 224x224 en mémoire."""

    def __init__(self, df: pd.DataFrame, transform: transforms.Compose) -> None:
        self.paths = [BASE_DIR / str(p) for p in df["image_path"].tolist()]
        self.labels = df["label"].astype(np.float32).tolist()
        self.transform = transform
        self.cached_imgs = [make_forensic_rgb(p, DL_IMG_SIZE) for p in self.paths]

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.transform(self.cached_imgs[idx])
        y = torch.tensor(self.labels[idx], dtype=torch.float32)
        return x, y


class SimpleCNN(nn.Module):
    """Architecture CNN personnalisée à 4 blocs convolutifs avec pooling spatial 4x4."""

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(256 * 16, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x).view(-1)


def _build_resnet18() -> nn.Module:
    """Construit un modèle ResNet-18 pré-entraîné adapté à l'entrée forensique 3 canaux."""
    try:
        model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    except Exception:
        model = models.resnet18(weights=None)

    for name, param in model.named_parameters():
        if not name.startswith(("layer3", "layer4", "fc")):
            param.requires_grad = False

    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(in_features, 1),
    )
    return model


def _evaluate_loader(model: nn.Module, loader: DataLoader, device: torch.device) -> Tuple[np.ndarray, np.ndarray, float]:
    """Évalue un modèle PyTorch sur un DataLoader et retourne (cibles, probabilités, perte moyenne)."""
    model.eval()
    criterion = nn.BCEWithLogitsLoss()
    probs: List[float] = []
    targets: List[float] = []
    total_loss = 0.0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x).view(-1)
            loss = criterion(logits, y)
            total_loss += float(loss.item()) * len(y)
            probs.extend(torch.sigmoid(logits).cpu().numpy().tolist())
            targets.extend(y.cpu().numpy().tolist())
    avg_loss = total_loss / max(1, len(targets))
    return np.array(targets, dtype=int), np.array(probs, dtype=float), avg_loss


def _train_model(
    model: nn.Module,
    name: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    epochs: int,
    lr: float,
    ckpt_path: Path,
    device: torch.device,
) -> Tuple[Dict[str, Any], Dict[str, List[float]]]:
    """Boucle d'entraînement complète avec sauvegarde du meilleur checkpoint selon l'AUC validation."""
    model = model.to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    history: Dict[str, List[float]] = {"train_loss": [], "val_loss": [], "val_auc": []}
    best_val_auc = -1.0
    best_val_loss = float("inf")

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        n_samples = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x).view(-1)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * len(y)
            n_samples += len(y)
        scheduler.step()

        train_loss = running_loss / max(1, n_samples)
        y_val, p_val, val_loss = _evaluate_loader(model, val_loader, device)
        val_auc = float(roc_auc_score(y_val, p_val))
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_auc"].append(val_auc)

        if val_auc > best_val_auc or (np.isclose(val_auc, best_val_auc) and val_loss < best_val_loss):
            best_val_auc = val_auc
            best_val_loss = val_loss
            torch.save(model.state_dict(), ckpt_path)

        print(f"[{name}] Epoch {epoch:02d}/{epochs} | train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | val_auc={val_auc:.3f}")

    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    y_test, p_test, _ = _evaluate_loader(model, test_loader, device)
    metrics = compute_metrics(y_test, p_test)
    return metrics, history


def _plot_training_history(histories: Dict[str, Dict[str, List[float]]], out_path: Path) -> None:
    """Trace l'évolution de la perte et de l'AUC de validation pour CNN et ResNet-18."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for name, h in histories.items():
        epochs = range(1, len(h["train_loss"]) + 1)
        axes[0].plot(epochs, h["train_loss"], label=f"{name} (train)")
        axes[0].plot(epochs, h["val_loss"], linestyle="--", label=f"{name} (val)")
        axes[1].plot(epochs, h["val_auc"], marker="o", label=name)
    axes[0].set_title("Évolution de la perte (BCE)")
    axes[0].set_xlabel("Époque")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].set_title("AUC sur le jeu de validation")
    axes[1].set_xlabel("Époque")
    axes[1].set_ylabel("AUC")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def train_deep_learning(metadata_path: Path = METADATA_PATH) -> Dict[str, Dict[str, Any]]:
    """Entraîne et évalue SimpleCNN et ResNet-18 (Transfer Learning) sur entrées forensiques."""
    ensure_dirs()
    _set_seed()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[DL] Périphérique utilisé : {device}")

    df = pd.read_csv(metadata_path)
    tfm = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    train_ds = DocumentDataset(df[df["split"] == "train"], tfm)
    val_ds = DocumentDataset(df[df["split"] == "val"], tfm)
    test_ds = DocumentDataset(df[df["split"] == "test"], tfm)

    train_loader = DataLoader(train_ds, batch_size=8, shuffle=True, drop_last=(len(train_ds) % 8 == 1))
    val_loader = DataLoader(val_ds, batch_size=8, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=8, shuffle=False)

    cnn_metrics, cnn_hist = _train_model(
        SimpleCNN(),
        "CNN",
        train_loader,
        val_loader,
        test_loader,
        epochs=10,
        lr=1e-3,
        ckpt_path=MODELS_DIR / "cnn_best.pt",
        device=device,
    )

    resnet_metrics, resnet_hist = _train_model(
        _build_resnet18(),
        "ResNet18",
        train_loader,
        val_loader,
        test_loader,
        epochs=8,
        lr=3e-4,
        ckpt_path=MODELS_DIR / "resnet18_best.pt",
        device=device,
    )

    _plot_training_history({"CNN": cnn_hist, "ResNet18": resnet_hist}, PLOTS_DIR / "dl_training_curves.png")

    results = {"CNN": cnn_metrics, "ResNet18 (Transfer Learning)": resnet_metrics}
    with open(OUTPUT_DIR / "dl_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    for name, m in results.items():
        print(
            f"[DL] {name:28s} | Acc={m['accuracy']:.3f} | F1={m['f1_score']:.3f} "
            f"| Prec={m['precision']:.3f} | Rec={m['recall']:.3f} | AUC={m['auc']:.3f}"
        )
    return results


if __name__ == "__main__":
    train_deep_learning()

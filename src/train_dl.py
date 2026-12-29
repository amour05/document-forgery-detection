"""Entraînement et évaluation des modèles Deep Learning : CNN personnalisé et ResNet-18 (Transfer Learning)."""

import io
import json
import random
from pathlib import Path
from typing import Any, Dict, List, Tuple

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


class _RandomJPEGCompression:
    """Applique une re-compression JPEG aléatoire (simule des scans/exports hétérogènes)."""

    def __init__(self, p: float = 0.3, quality_range: Tuple[int, int] = (65, 95)) -> None:
        self.p = p
        self.quality_range = quality_range

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() >= self.p:
            return img
        buf = io.BytesIO()
        quality = random.randint(self.quality_range[0], self.quality_range[1])
        img.save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        return Image.open(buf).convert("RGB")


class DocumentDataset(Dataset):
    """Dataset PyTorch chargeant les images de documents et leurs étiquettes (0 ou 1)."""

    def __init__(self, df: pd.DataFrame, transform: transforms.Compose) -> None:
        self.paths = [BASE_DIR / str(p) for p in df["image_path"].tolist()]
        self.labels = df["label"].astype(np.float32).tolist()
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img = Image.open(self.paths[idx]).convert("RGB")
        x = self.transform(img)
        y = torch.tensor(self.labels[idx], dtype=torch.float32)
        return x, y


class SimpleCNN(nn.Module):
    """Architecture CNN personnalisée à 4 blocs convolutifs avec pooling spatial 4x4."""

    def __init__(self) -> None:
        super().__init__()
        # Extracteur de caractéristiques visuelles (3 -> 32 -> 64 -> 128 -> 256 canaux)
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
            # Conserve une grille 4x4 pour préserver la localisation des zones falsifiées
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        # Tête de classification binaire
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(256 * 16, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x).squeeze(-1)


def _build_resnet18() -> nn.Module:
    """Construit un modèle ResNet-18 pré-entraîné sur ImageNet adapté à la classification binaire."""
    try:
        model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    except Exception:
        # Solution de repli sans poids pré-entraînés si hors ligne
        model = models.resnet18(weights=None)

    # Gèle les couches basses (conv1, layer1, layer2) et fine-tune layer3, layer4 et fc
    for name, param in model.named_parameters():
        if not name.startswith(("layer3", "layer4", "fc")):
            param.requires_grad = False

    # Remplace la dernière couche (1000 classes ImageNet -> 1 sortie binaire)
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
            logits = model(x).squeeze(-1)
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
            optimizer.zero_grad()          # Réinitialise les gradients
            logits = model(x).squeeze(-1)  # Passage avant
            loss = criterion(logits, y)    # Calcul de la perte BCE
            loss.backward()                # Rétropropagation
            optimizer.step()               # Mise à jour des poids
            running_loss += float(loss.item()) * len(y)
            n_samples += len(y)
        scheduler.step()

        # Évaluation en fin d'époque sur le jeu de validation
        train_loss = running_loss / max(1, n_samples)
        y_val, p_val, val_loss = _evaluate_loader(model, val_loader, device)
        val_auc = float(roc_auc_score(y_val, p_val))
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_auc"].append(val_auc)

        # Sauvegarde le modèle s'il améliore l'AUC de validation (ou la perte en cas d'égalité)
        if val_auc > best_val_auc or (np.isclose(val_auc, best_val_auc) and val_loss < best_val_loss):
            best_val_auc = val_auc
            best_val_loss = val_loss
            torch.save(model.state_dict(), ckpt_path)

        print(f"[{name}] Epoch {epoch:02d}/{epochs} | train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | val_auc={val_auc:.3f}")

    # Recharge le meilleur modèle sauvegardé avant l'évaluation finale sur le jeu de test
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
    """Entraîne et évalue SimpleCNN et ResNet-18 (Transfer Learning)."""
    ensure_dirs()
    _set_seed()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[DL] Périphérique utilisé : {device}")

    df = pd.read_csv(metadata_path)
    # Normalisation standard ImageNet pour les réseaux convolutifs
    norm = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

    # Data Augmentation uniquement sur l'entraînement pour limiter la mémorisation des gabarits
    train_tfm = transforms.Compose(
        [
            _RandomJPEGCompression(p=0.3, quality_range=(65, 95)),
            transforms.Resize((DL_IMG_SIZE, DL_IMG_SIZE)),
            transforms.RandomAffine(
                degrees=3,
                translate=(0.03, 0.03),
                scale=(0.95, 1.05),
                fill=(245, 245, 245),
            ),
            transforms.RandomHorizontalFlip(p=0.25),
            transforms.ColorJitter(brightness=0.12, contrast=0.12, saturation=0.10, hue=0.03),
            transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 0.8))], p=0.2),
            transforms.ToTensor(),
            norm,
        ]
    )

    # Prétraitement déterministe pour la validation et le test
    eval_tfm = transforms.Compose(
        [
            transforms.Resize((DL_IMG_SIZE, DL_IMG_SIZE)),
            transforms.ToTensor(),
            norm,
        ]
    )

    train_ds = DocumentDataset(df[df["split"] == "train"], train_tfm)
    val_ds = DocumentDataset(df[df["split"] == "val"], eval_tfm)
    test_ds = DocumentDataset(df[df["split"] == "test"], eval_tfm)

    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=16, shuffle=False)

    # 1. Entraînement du CNN personnalisé
    cnn_metrics, cnn_hist = _train_model(
        SimpleCNN(),
        "CNN",
        train_loader,
        val_loader,
        test_loader,
        epochs=12,
        lr=1e-3,
        ckpt_path=MODELS_DIR / "cnn_best.pt",
        device=device,
    )

    # 2. Entraînement de ResNet-18 avec Transfer Learning
    resnet_metrics, resnet_hist = _train_model(
        _build_resnet18(),
        "ResNet18",
        train_loader,
        val_loader,
        test_loader,
        epochs=10,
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

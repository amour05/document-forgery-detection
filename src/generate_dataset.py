"""Indexation de la base de données d'images existante (data/original et data/forged).
Génère automatiquement le fichier data/metadata.csv avec un découpage stratifié
Train (70 %) / Validation (15 %) / Test (15 %).
"""

import random
from pathlib import Path
from typing import Dict, List

import pandas as pd

from src.config import FORGED_DIR, METADATA_PATH, ORIGINAL_DIR, RANDOM_SEED, ensure_dirs


def build_metadata_from_folders(seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Construit metadata.csv à partir des images présentes dans data/original et data/forged."""
    ensure_dirs()
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    # Recherche récursive pour supporter d'éventuels sous-dossiers
    orig_files = sorted([p for p in ORIGINAL_DIR.rglob("*") if p.is_file() and p.suffix.lower() in exts])
    forged_files = sorted([p for p in FORGED_DIR.rglob("*") if p.is_file() and p.suffix.lower() in exts])

    if not orig_files or not forged_files:
        raise RuntimeError(
            f"Dossiers incomplets : {len(orig_files)} originaux dans {ORIGINAL_DIR}, "
            f"{len(forged_files)} falsifiés dans {FORGED_DIR}."
        )

    rng = random.Random(seed)

    def _assign_splits(files: List[Path], label: int, category: str, start_id: int) -> List[Dict[str, object]]:
        """Attribue aléatoirement chaque image à train (70%), val (15%) ou test (15%)."""
        idxs = list(range(len(files)))
        rng.shuffle(idxs)
        n_train = int(0.70 * len(files))
        n_val = int(0.15 * len(files))
        rows: List[Dict[str, object]] = []
        for pos, f_idx in enumerate(idxs):
            split = "train" if pos < n_train else ("val" if pos < n_train + n_val else "test")
            p = files[f_idx]
            rows.append(
                {
                    "doc_id": start_id + f_idx,
                    "image_path": str(p.relative_to(ORIGINAL_DIR.parent.parent)),
                    "label": label,
                    "category": category,
                    "doc_type": p.parent.name if p.parent not in (ORIGINAL_DIR, FORGED_DIR) else "custom",
                    "tamper_type": "custom" if label == 1 else "none",
                    "mask_path": "",
                    "split": split,
                }
            )
        return rows

    records = _assign_splits(orig_files, 0, "original", 0) + _assign_splits(
        forged_files, 1, "forged", len(orig_files)
    )
    df = pd.DataFrame(records)
    df.to_csv(METADATA_PATH, index=False)
    print(f"[Dataset] Indexé {len(df)} images ({len(orig_files)} originaux, {len(forged_files)} falsifiés) -> {METADATA_PATH}")
    return df


if __name__ == "__main__":
    build_metadata_from_folders()

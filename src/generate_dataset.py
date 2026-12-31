"""Indexation de la base de données d'images existante (data/original et data/forged).
Génère automatiquement le fichier data/metadata.csv avec un découpage stratifié
par paire (Train 70 % / Validation 15 % / Test 15 %) afin qu'un document original
et sa version falsifiée restent toujours dans le même sous-ensemble.
"""

import random
import re
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from PIL import Image

from src.normalize import normalize_image
from src.config import FORGED_DIR, METADATA_PATH, ORIGINAL_DIR, RANDOM_SEED, ensure_dirs


def _extract_group_key(path: Path) -> str:
    """Extrait l'identifiant commun d'une paire (ex: 'doc_001' pour doc_001_orig et doc_001_forged_*)."""
    stem = path.stem
    m = re.match(r"^(.+?)_(?:orig|forged)(?:_.*)?$", stem, flags=re.IGNORECASE)
    return m.group(1) if m else stem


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

    # Regroupe les paires (original + falsifié) sous la même clé pour éviter toute fuite train/test
    all_items = [(p, 0, "original") for p in orig_files] + [(p, 1, "forged") for p in forged_files]
    groups = sorted({_extract_group_key(p) for p, _, _ in all_items})
    rng = random.Random(seed)
    rng.shuffle(groups)

    n_train = int(0.70 * len(groups))
    n_val = int(0.15 * len(groups))
    group_to_split: Dict[str, str] = {}
    for pos, g in enumerate(groups):
        group_to_split[g] = "train" if pos < n_train else ("val" if pos < n_train + n_val else "test")

    # Les quasi-doublons (même document sous deux identifiants) vont dans le même lot
    thumbs = [np.asarray(Image.open(p).convert("L").resize((256, 256)), dtype=np.float32) for p in orig_files]
    keys = [_extract_group_key(p) for p in orig_files]
    for i in range(len(orig_files)):
        for j in range(i):
            if np.abs(thumbs[i] - thumbs[j]).mean() < 2.0:
                old, new = group_to_split[keys[i]], group_to_split[keys[j]]
                if old != new:
                    for k, t in enumerate(thumbs):
                        if group_to_split[keys[k]] == old and np.abs(thumbs[i] - t).mean() < 2.0:
                            group_to_split[keys[k]] = new

    records: List[Dict[str, object]] = []
    for idx, (p, label, category) in enumerate(all_items):
        g_key = _extract_group_key(p)
        root = ORIGINAL_DIR if label == 0 else FORGED_DIR
        normalized = normalize_image(p, ORIGINAL_DIR.parent / "normalized" / category / p.relative_to(root).with_suffix(".jpg"))
        records.append(
            {
                "doc_id": idx,
                "group_key": g_key,
                "image_path": normalized.relative_to(ORIGINAL_DIR.parent.parent).as_posix(),
                "label": label,
                "category": category,
                "doc_type": p.parent.name if p.parent not in (ORIGINAL_DIR, FORGED_DIR) else "custom",
                "tamper_type": "custom" if label == 1 else "none",
                "mask_path": "",
                "split": group_to_split[g_key],
            }
        )

    df = pd.DataFrame(records)
    df.to_csv(METADATA_PATH, index=False)
    print(
        f"[Dataset] Indexé {len(df)} images ({len(orig_files)} originaux, {len(forged_files)} falsifiés, "
        f"{len(groups)} groupes) -> {METADATA_PATH}"
    )
    return df


if __name__ == "__main__":
    build_metadata_from_folders()

"""Ré-enregistre chaque image avec les mêmes réglages, pour les deux classes.

Sans cela, les modèles peuvent apprendre la façon dont un fichier a été
enregistré (table de quantification JPEG) au lieu de la falsification.
"""
from pathlib import Path

from PIL import Image, ImageOps

JPEG_QUALITY = 90


def normalize_image(source: Path, destination: Path) -> Path:
    """Redresse (EXIF), convertit en RGB et enregistre en JPEG à réglages fixes."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(source) as image:
        rgb = ImageOps.exif_transpose(image).convert("RGB")
    rgb.save(destination, format="JPEG", quality=JPEG_QUALITY, subsampling=2)
    return destination

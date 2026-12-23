from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern

from src.config import BASE_DIR, DOC_HEIGHT, DOC_WIDTH, FEATURES_PATH, METADATA_PATH, ensure_dirs


def _extract_texture_features(gray: np.ndarray) -> Dict[str, float]:
    """Extrait les caractéristiques de texture (GLCM + LBP)."""
    feats: Dict[str, float] = {}
    # Quantification en 32 niveaux pour GLCM rapide et robuste
    quantized = (gray // 8).astype(np.uint8)
    glcm = graycomatrix(
        quantized,
        distances=[1, 3],
        angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
        levels=32,
        symmetric=True,
        normed=True,
    )
    for prop in ["contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM"]:
        val = graycoprops(glcm, prop)
        feats[f"tex_glcm_{prop}_mean"] = float(np.mean(val))
        feats[f"tex_glcm_{prop}_std"] = float(np.std(val))

    lbp = local_binary_pattern(gray, P=8, R=1, method="uniform")
    hist, _ = np.histogram(lbp.ravel(), bins=np.arange(0, 11), range=(0, 10), density=True)
    for i, v in enumerate(hist):
        feats[f"tex_lbp_bin_{i}"] = float(v)
    return feats


def _extract_contour_features(gray: np.ndarray) -> Dict[str, float]:
    """Extrait les caractéristiques de contours (Canny, Sobel, Laplacien, géométrie)."""
    feats: Dict[str, float] = {}
    edges = cv2.Canny(gray, 80, 180)
    feats["cnt_canny_density"] = float(np.mean(edges > 0))

    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    feats["cnt_sobel_mean"] = float(np.mean(mag))
    feats["cnt_sobel_std"] = float(np.std(mag))
    feats["cnt_sobel_p95"] = float(np.percentile(mag, 95))

    lap = cv2.Laplacian(gray, cv2.CV_64F)
    feats["cnt_laplacian_var"] = float(np.var(lap))
    feats["cnt_laplacian_abs_mean"] = float(np.mean(np.abs(lap)))

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    areas = [cv2.contourArea(c) for c in contours]
    feats["cnt_num_contours"] = float(len(contours))
    feats["cnt_area_mean"] = float(np.mean(areas)) if areas else 0.0
    feats["cnt_area_std"] = float(np.std(areas)) if areas else 0.0
    return feats


def _extract_histogram_features(bgr: np.ndarray, gray: np.ndarray) -> Dict[str, float]:
    """Extrait les histogrammes d'intensité (Niveaux de gris, HSV) et moments statistiques."""
    feats: Dict[str, float] = {}
    g_hist = cv2.calcHist([gray], [0], None, [16], [0, 256]).flatten()
    g_hist = g_hist / (g_hist.sum() + 1e-8)
    for i, v in enumerate(g_hist):
        feats[f"hist_gray_bin_{i}"] = float(v)

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    for ch_idx, ch_name in [(1, "sat"), (2, "val")]:
        h = cv2.calcHist([hsv], [ch_idx], None, [8], [0, 256]).flatten()
        h = h / (h.sum() + 1e-8)
        for i, v in enumerate(h):
            feats[f"hist_{ch_name}_bin_{i}"] = float(v)

    flat = gray.ravel().astype(np.float64)
    feats["hist_gray_mean"] = float(np.mean(flat))
    feats["hist_gray_std"] = float(np.std(flat))
    feats["hist_gray_skew"] = float(skew(flat))
    feats["hist_gray_kurtosis"] = float(kurtosis(flat))
    p = g_hist[g_hist > 0]
    feats["hist_gray_entropy"] = float(-np.sum(p * np.log2(p)))
    return feats


def _extract_fourier_features(gray: np.ndarray) -> Dict[str, float]:
    """Extrait les caractéristiques fréquentielles via Transformée de Fourier 2D (FFT)."""
    feats: Dict[str, float] = {}
    f = np.fft.fft2(gray.astype(np.float32))
    fshift = np.fft.fftshift(f)
    mag = np.abs(fshift)
    log_mag = np.log1p(mag)

    feats["fft_log_mag_mean"] = float(np.mean(log_mag))
    feats["fft_log_mag_std"] = float(np.std(log_mag))
    feats["fft_log_mag_max"] = float(np.max(log_mag))

    h, w = gray.shape
    cy, cx = h // 2, w // 2
    yy, xx = np.ogrid[:h, :w]
    dist = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    max_r = np.sqrt(cy ** 2 + cx ** 2) + 1e-8
    norm_r = dist / max_r

    power = mag ** 2
    total_power = float(np.sum(power)) + 1e-8

    bands = [(0.0, 0.15, "low"), (0.15, 0.40, "mid"), (0.40, 0.70, "high"), (0.70, 1.01, "vhigh")]
    band_energies: Dict[str, float] = {}
    for r_min, r_max, name in bands:
        mask = (norm_r >= r_min) & (norm_r < r_max)
        ratio = float(np.sum(power[mask]) / total_power)
        band_energies[name] = ratio
        feats[f"fft_energy_{name}"] = ratio

    feats["fft_high_low_ratio"] = float((band_energies["high"] + band_energies["vhigh"]) / (band_energies["low"] + 1e-8))

    p_norm = power.ravel() / total_power
    p_norm = p_norm[p_norm > 0]
    feats["fft_spectral_entropy"] = float(-np.sum(p_norm * np.log2(p_norm)))
    return feats


def extract_image_features(image_path: Path) -> Dict[str, float]:
    """Extrait l'ensemble des 4 familles de caractéristiques pour une image normalisée en 512x512."""
    bgr = cv2.imread(str(image_path))
    if bgr is None:
        raise FileNotFoundError(f"Impossible de lire l'image : {image_path}")
    if (bgr.shape[1], bgr.shape[0]) != (DOC_WIDTH, DOC_HEIGHT):
        bgr = cv2.resize(bgr, (DOC_WIDTH, DOC_HEIGHT), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    feats: Dict[str, float] = {}
    feats.update(_extract_texture_features(gray))
    feats.update(_extract_contour_features(gray))
    feats.update(_extract_histogram_features(bgr, gray))
    feats.update(_extract_fourier_features(gray))
    return feats


def extract_all_features(metadata_path: Path = METADATA_PATH, output_path: Path = FEATURES_PATH) -> pd.DataFrame:
    """Extrait les caractéristiques pour toute la base de données et sauvegarde en CSV."""
    ensure_dirs()
    meta = pd.read_csv(metadata_path)
    rows: List[Dict[str, object]] = []
    for _, row in meta.iterrows():
        img_abs = BASE_DIR / str(row["image_path"])
        feats = extract_image_features(img_abs)
        feats["doc_id"] = int(row["doc_id"])
        feats["label"] = int(row["label"])
        feats["doc_type"] = str(row["doc_type"])
        feats["tamper_type"] = str(row["tamper_type"])
        feats["split"] = str(row["split"])
        feats["image_path"] = str(row["image_path"])
        rows.append(feats)

    df = pd.DataFrame(rows)
    df.to_csv(output_path, index=False)
    feature_cols = [c for c in df.columns if c.startswith(("tex_", "cnt_", "hist_", "fft_"))]
    print(f"[Features] {len(feature_cols)} caractéristiques extraites pour {len(df)} images -> {output_path}")
    return df


if __name__ == "__main__":
    extract_all_features()

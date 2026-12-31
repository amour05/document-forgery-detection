"""Extraction des 4 familles de caractéristiques demandées :
1. Texture (GLCM + LBP)
2. Contours (Canny, Sobel, Laplacien, géométrie)
3. Histogrammes (Niveaux de gris, HSV, moments statistiques)
4. Caractéristiques fréquentielles (Transformée de Fourier 2D)
"""

import gc
import io
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import kurtosis, skew
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern

from src.config import BASE_DIR, DOC_HEIGHT, DOC_WIDTH, FEATURES_PATH, METADATA_PATH, ensure_dirs


def _extract_texture_features(gray: np.ndarray) -> Dict[str, float]:
    """Extrait les caractéristiques de texture (GLCM + LBP)."""
    feats: Dict[str, float] = {}

    # Quantification en 32 niveaux (0..31) pour accélérer et stabiliser la matrice GLCM
    quantized = (gray // 8).astype(np.uint8)
    # Matrice de co-occurrence des niveaux de gris sur 2 distances et 4 orientations
    glcm = graycomatrix(
        quantized,
        distances=[1, 3],
        angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
        levels=32,
        symmetric=True,
        normed=True,
    )
    # Moyenne et écart-type des 6 descripteurs classiques de Haralick
    for prop in ["contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM"]:
        val = graycoprops(glcm, prop)
        feats[f"tex_glcm_{prop}_mean"] = float(np.mean(val))
        feats[f"tex_glcm_{prop}_std"] = float(np.std(val))

    # Motifs binaires locaux (LBP) : 8 voisins sur un rayon de 1 pixel, encodage uniforme (10 bins)
    lbp = local_binary_pattern(gray, P=8, R=1, method="uniform")
    hist, _ = np.histogram(lbp.ravel(), bins=np.arange(0, 11), range=(0, 10), density=True)
    for i, v in enumerate(hist):
        feats[f"tex_lbp_bin_{i}"] = float(v)
    return feats


def _extract_contour_features(gray: np.ndarray) -> Dict[str, float]:
    """Extrait les caractéristiques de contours (Canny, Sobel, Laplacien, géométrie)."""
    feats: Dict[str, float] = {}

    # Détection de contours Canny -> proportion de pixels de contours dans l'image
    edges = cv2.Canny(gray, 80, 180)
    feats["cnt_canny_density"] = float(np.mean(edges > 0))

    # Gradients horizontaux (gx) et verticaux (gy) via filtre de Sobel 3x3
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)  # Norme du gradient en chaque pixel
    feats["cnt_sobel_mean"] = float(np.mean(mag))
    feats["cnt_sobel_std"] = float(np.std(mag))
    feats["cnt_sobel_p95"] = float(np.percentile(mag, 95))

    # Laplacien (dérivée seconde) : mesure la netteté locale et les transitions brusques
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    feats["cnt_laplacian_var"] = float(np.var(lap))
    feats["cnt_laplacian_abs_mean"] = float(np.mean(np.abs(lap)))

    # Extraction des composantes connexes de contours et statistiques sur leurs aires
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    areas = [cv2.contourArea(c) for c in contours]
    feats["cnt_num_contours"] = float(len(contours))
    feats["cnt_area_mean"] = float(np.mean(areas)) if areas else 0.0
    feats["cnt_area_std"] = float(np.std(areas)) if areas else 0.0
    return feats


def _extract_histogram_features(bgr: np.ndarray, gray: np.ndarray) -> Dict[str, float]:
    """Extrait les histogrammes d'intensité (Niveaux de gris, HSV) et moments statistiques."""
    feats: Dict[str, float] = {}

    # Histogramme normalisé des niveaux de gris en 16 classes
    g_hist = cv2.calcHist([gray], [0], None, [16], [0, 256]).flatten()
    g_hist = g_hist / (g_hist.sum() + 1e-8)
    for i, v in enumerate(g_hist):
        feats[f"hist_gray_bin_{i}"] = float(v)

    # Conversion BGR -> HSV pour capturer les histogrammes de Saturation (S) et Luminosité (V)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    for ch_idx, ch_name in [(1, "sat"), (2, "val")]:
        h = cv2.calcHist([hsv], [ch_idx], None, [8], [0, 256]).flatten()
        h = h / (h.sum() + 1e-8)
        for i, v in enumerate(h):
            feats[f"hist_{ch_name}_bin_{i}"] = float(v)

    # Moments statistiques d'ordre 1 à 4 + entropie de Shannon
    flat = gray.ravel().astype(np.float64)
    feats["hist_gray_mean"] = float(np.mean(flat))
    feats["hist_gray_std"] = float(np.std(flat))
    feats["hist_gray_skew"] = float(skew(flat))         # Asymétrie
    feats["hist_gray_kurtosis"] = float(kurtosis(flat)) # Aplatissement
    p = g_hist[g_hist > 0]
    feats["hist_gray_entropy"] = float(-np.sum(p * np.log2(p)))
    return feats


def _extract_fourier_features(gray: np.ndarray) -> Dict[str, float]:
    """Extrait les caractéristiques fréquentielles via Transformée de Fourier 2D (FFT)."""
    feats: Dict[str, float] = {}

    # Transformée de Fourier rapide 2D puis centrage des basses fréquences au milieu
    f = np.fft.fft2(gray.astype(np.float32))
    fshift = np.fft.fftshift(f)
    mag = np.abs(fshift)
    log_mag = np.log1p(mag)  # Échelle logarithmique pour compresser la dynamique

    feats["fft_log_mag_mean"] = float(np.mean(log_mag))
    feats["fft_log_mag_std"] = float(np.std(log_mag))
    feats["fft_log_mag_max"] = float(np.max(log_mag))

    # Calcul de la distance radiale normalisée par rapport au centre du spectre
    h, w = gray.shape
    cy, cx = h // 2, w // 2
    yy, xx = np.ogrid[:h, :w]
    dist = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    max_r = np.sqrt(cy ** 2 + cx ** 2) + 1e-8
    norm_r = dist / max_r

    # Répartition de l'énergie spectrale dans 4 anneaux fréquentiels
    power = mag ** 2
    total_power = float(np.sum(power)) + 1e-8
    bands = [(0.0, 0.15, "low"), (0.15, 0.40, "mid"), (0.40, 0.70, "high"), (0.70, 1.01, "vhigh")]
    band_energies: Dict[str, float] = {}
    for r_min, r_max, name in bands:
        mask = (norm_r >= r_min) & (norm_r < r_max)
        ratio = float(np.sum(power[mask]) / total_power)
        band_energies[name] = ratio
        feats[f"fft_energy_{name}"] = ratio

    # Ratio hautes fréquences / basses fréquences (sensible aux ajouts et compressions)
    feats["fft_high_low_ratio"] = float((band_energies["high"] + band_energies["vhigh"]) / (band_energies["low"] + 1e-8))

    # Entropie spectrale mesurant la dispersion de l'énergie en fréquence
    p_norm = power.ravel() / total_power
    p_norm = p_norm[p_norm > 0]
    feats["fft_spectral_entropy"] = float(-np.sum(p_norm * np.log2(p_norm)))
    return feats


def _extract_local_forensic_features(bgr: np.ndarray, gray: np.ndarray) -> Dict[str, float]:
    """Extrait des statistiques d'anomalies locales sur grille 32x32 à résolution native."""
    feats: Dict[str, float] = {}
    h, w = gray.shape
    gh, gw = max(1, h // 32), max(1, w // 32)
    g32 = gray.astype(np.float32)

    # 1. Résidu passe-haut (filtre médian) -> détecte les zones lissées (effacement) ou ajoutées
    hp = np.abs(g32 - cv2.medianBlur(gray, 5).astype(np.float32))
    # 2. Laplacien local -> discontinuités de contours / bordures collées
    lap = np.abs(cv2.Laplacian(g32, cv2.CV_32F))
    # 3. Résidu chromatique R - G
    rg = np.abs(cv2.Laplacian(bgr[:, :, 2].astype(np.float32) - bgr[:, :, 1].astype(np.float32), cv2.CV_32F))
    # 4. Carte ELA (Error Level Analysis) à la résolution native (Q=85)
    rgb_pil = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    buf = io.BytesIO()
    rgb_pil.save(buf, format="JPEG", quality=85)
    buf.seek(0)
    resaved = np.array(Image.open(buf).convert("RGB"), dtype=np.uint8)
    ela = cv2.absdiff(bgr[:, :, ::-1], resaved).mean(axis=2, dtype=np.float32)

    for name, m in [("hp", hp), ("lap", lap), ("rg", rg), ("ela", ela)]:
        blk = m[: gh * 32, : gw * 32].reshape(32, gh, 32, gw).mean(axis=(1, 3)).ravel()
        med = float(np.median(blk)) + 1e-6
        mad = float(np.median(np.abs(blk - med))) + 1e-6
        feats[f"for_{name}_max_med"] = float(np.max(blk) / med)
        feats[f"for_{name}_p99_med"] = float(np.percentile(blk, 99) / med)
        feats[f"for_{name}_min_med"] = float(np.min(blk) / med)
        feats[f"for_{name}_zmax"] = float((np.max(blk) - med) / mad)

    # Cartes forensiques dilatées (512x512) -> Texture, Contours, Fourier sur ELA & Passe-haut
    ela_u8 = cv2.resize(np.clip(cv2.dilate(ela, np.ones((7, 7), np.uint8)) * 12.0, 0, 255).astype(np.uint8), (DOC_WIDTH, DOC_HEIGHT), interpolation=cv2.INTER_AREA)
    hp_u8 = cv2.resize(np.clip(cv2.dilate(hp, np.ones((7, 7), np.uint8)) * 8.0, 0, 255).astype(np.uint8), (DOC_WIDTH, DOC_HEIGHT), interpolation=cv2.INTER_AREA)
    for map_name, fmap in [("ela_map", ela_u8), ("hp_map", hp_u8)]:
        feats[f"for_{map_name}_mean"] = float(np.mean(fmap))
        feats[f"for_{map_name}_std"] = float(np.std(fmap))
        feats[f"for_{map_name}_p95"] = float(np.percentile(fmap, 95))
        feats[f"for_{map_name}_p99"] = float(np.percentile(fmap, 99))
        feats[f"for_{map_name}_hot30"] = float(np.mean(fmap > 30))
        feats[f"for_{map_name}_hot80"] = float(np.mean(fmap > 80))
        for k_t, v_t in _extract_texture_features(fmap).items():
            feats[f"for_{map_name}_{k_t}"] = v_t
        for k_c, v_c in _extract_contour_features(fmap).items():
            feats[f"for_{map_name}_{k_c}"] = v_c
        for k_f, v_f in _extract_fourier_features(fmap).items():
            feats[f"for_{map_name}_{k_f}"] = v_f
    return feats


def extract_image_features(image_path: Path) -> Dict[str, float]:
    """Extrait l'ensemble des caractéristiques (forensiques natives + 4 familles standardisées)."""
    bgr_native = cv2.imread(str(image_path))
    if bgr_native is None:
        raise FileNotFoundError(f"Impossible de lire l'image : {image_path}")
    gray_native = cv2.cvtColor(bgr_native, cv2.COLOR_BGR2GRAY)

    # Descripteurs forensiques calculés AVANT redimensionnement pour préserver les micro-retouches
    feats: Dict[str, float] = {}
    feats.update(_extract_local_forensic_features(bgr_native, gray_native))

    # Normalise la résolution en 512x512 pour les 4 familles globales
    if (bgr_native.shape[1], bgr_native.shape[0]) != (DOC_WIDTH, DOC_HEIGHT):
        bgr = cv2.resize(bgr_native, (DOC_WIDTH, DOC_HEIGHT), interpolation=cv2.INTER_AREA)
    else:
        bgr = bgr_native
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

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

    # Parcourt chaque image référencée dans metadata.csv
    for i_row, (_, row) in enumerate(meta.iterrows()):
        img_abs = BASE_DIR / str(row["image_path"])
        feats = extract_image_features(img_abs)
        feats["doc_id"] = int(row["doc_id"])
        feats["label"] = int(row["label"])
        feats["doc_type"] = str(row["doc_type"])
        feats["tamper_type"] = str(row["tamper_type"])
        feats["split"] = str(row["split"])
        feats["image_path"] = str(row["image_path"])
        rows.append(feats)
        if i_row % 50 == 49:
            gc.collect()

    df = pd.DataFrame(rows)
    df.to_csv(output_path, index=False)
    feature_cols = [c for c in df.columns if c.startswith(("for_", "tex_", "cnt_", "hist_", "fft_"))]
    print(f"[Features] {len(feature_cols)} caractéristiques extraites pour {len(df)} images -> {output_path}")
    return df


if __name__ == "__main__":
    extract_all_features()

"""Entraînement et évaluation des modèles de Machine Learning classique : SVM et Random Forest."""

import json
import pickle
from pathlib import Path
from typing import Any, Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.config import FEATURES_PATH, MODELS_DIR, OUTPUT_DIR, PLOTS_DIR, RANDOM_SEED, ensure_dirs


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> Dict[str, Any]:
    """Calcule Accuracy, F1-score, Precision, Recall, AUC et les points de la courbe ROC."""
    # Conversion des probabilités continues en classes binaires (0 = original, 1 = falsifié)
    y_pred = (y_prob >= threshold).astype(int)
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "auc": float(roc_auc_score(y_true, y_prob)),
        "y_true": y_true.tolist(),
        "y_prob": y_prob.tolist(),
        "y_pred": y_pred.tolist(),
        "fpr": fpr.tolist(),
        "tpr": tpr.tolist(),
    }


def _select_best_svm(
    X_train: np.ndarray, y_train: np.ndarray, X_val: np.ndarray, y_val: np.ndarray
) -> Pipeline:
    """Sélectionne les meilleurs hyperparamètres SVM (noyau + C) sur le jeu de validation."""
    best_auc = -1.0
    best_pipe = None
    for kernel in ["rbf", "linear"]:
        for c_val in [0.1, 1.0, 10.0, 50.0]:
            # Pipeline : standardisation obligatoire pour SVM + calibration probabiliste
            pipe = Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "svm",
                        CalibratedClassifierCV(
                            SVC(C=c_val, kernel=kernel, random_state=RANDOM_SEED),
                            cv=3,
                            ensemble=False,
                        ),
                    ),
                ]
            )
            pipe.fit(X_train, y_train)
            val_prob = pipe.predict_proba(X_val)[:, 1]
            auc = roc_auc_score(y_val, val_prob)
            if auc > best_auc:
                best_auc = auc
                best_pipe = pipe
    assert best_pipe is not None
    return best_pipe


def _select_best_rf(
    X_train: np.ndarray, y_train: np.ndarray, X_val: np.ndarray, y_val: np.ndarray
) -> RandomForestClassifier:
    """Sélectionne les meilleurs hyperparamètres Random Forest sur le jeu de validation."""
    best_auc = -1.0
    best_rf = None
    for n_est in [100, 200, 300]:
        for max_depth in [None, 8, 14]:
            rf = RandomForestClassifier(
                n_estimators=n_est,
                max_depth=max_depth,
                random_state=RANDOM_SEED,
                n_jobs=-1,  # Utilise tous les cœurs CPU disponibles
            )
            rf.fit(X_train, y_train)
            val_prob = rf.predict_proba(X_val)[:, 1]
            auc = roc_auc_score(y_val, val_prob)
            if auc > best_auc:
                best_auc = auc
                best_rf = rf
    assert best_rf is not None
    return best_rf


def _plot_rf_importance(rf: RandomForestClassifier, feature_names: List[str], out_path: Path) -> None:
    """Sauvegarde le top 15 des caractéristiques les plus discriminantes pour Random Forest."""
    importances = rf.feature_importances_
    idx = np.argsort(importances)[-15:]
    plt.figure(figsize=(9, 6))
    plt.barh([feature_names[i] for i in idx], importances[idx], color="#2b5c8f")
    plt.xlabel("Importance (Gini)")
    plt.title("Top 15 des caractéristiques - Random Forest")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def train_classical_ml(features_path: Path = FEATURES_PATH) -> Dict[str, Dict[str, Any]]:
    """Entraîne et évalue SVM et Random Forest sur toutes les caractéristiques extraites (forensiques et globales)."""
    ensure_dirs()
    df = pd.read_csv(features_path)
    feature_cols = [c for c in df.columns if c.startswith(("for_", "tex_", "cnt_", "hist_", "fft_"))]

    # Séparation stricte selon les splits définis par paires dans metadata.csv
    train_df = df[df["split"] == "train"]
    val_df = df[df["split"] == "val"]
    test_df = df[df["split"] == "test"]

    X_train, y_train = train_df[feature_cols].values, train_df["label"].values
    X_val, y_val = val_df[feature_cols].values, val_df["label"].values
    X_test, y_test = test_df[feature_cols].values, test_df["label"].values

    # Fusion train + val pour l'entraînement final une fois les hyperparamètres choisis
    X_tr_val = np.vstack([X_train, X_val])
    y_tr_val = np.concatenate([y_train, y_val])

    # 1. SVM
    svm_model = _select_best_svm(X_train, y_train, X_val, y_val)
    svm_model.fit(X_tr_val, y_tr_val)
    svm_prob = svm_model.predict_proba(X_test)[:, 1]
    svm_metrics = compute_metrics(y_test, svm_prob)

    # 2. Random Forest
    rf_model = _select_best_rf(X_train, y_train, X_val, y_val)
    rf_model.fit(X_tr_val, y_tr_val)
    rf_prob = rf_model.predict_proba(X_test)[:, 1]
    rf_metrics = compute_metrics(y_test, rf_prob)

    # Sauvegarde des modèles entraînés sur disque (.pkl)
    with open(MODELS_DIR / "svm_pipeline.pkl", "wb") as f:
        pickle.dump(svm_model, f)
    with open(MODELS_DIR / "rf_model.pkl", "wb") as f:
        pickle.dump(rf_model, f)

    # Graphique d'importance des variables
    _plot_rf_importance(rf_model, feature_cols, PLOTS_DIR / "rf_feature_importance.png")

    # Sauvegarde des métriques au format JSON pour evaluate.py
    results = {"SVM": svm_metrics, "Random Forest": rf_metrics}
    with open(OUTPUT_DIR / "ml_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    for name, m in results.items():
        print(
            f"[ML] {name:14s} | Acc={m['accuracy']:.3f} | F1={m['f1_score']:.3f} "
            f"| Prec={m['precision']:.3f} | Rec={m['recall']:.3f} | AUC={m['auc']:.3f}"
        )
    return results


if __name__ == "__main__":
    train_classical_ml()

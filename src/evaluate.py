import json
from pathlib import Path
from typing import Any, Dict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix

from src.config import OUTPUT_DIR, PLOTS_DIR, ensure_dirs


def generate_comparison_report(
    ml_results_path: Path = OUTPUT_DIR / "ml_results.json",
    dl_results_path: Path = OUTPUT_DIR / "dl_results.json",
) -> pd.DataFrame:
    """Agrège les résultats ML et DL, génère le tableau comparatif et les graphiques."""
    ensure_dirs()
    all_results: Dict[str, Dict[str, Any]] = {}
    with open(ml_results_path, "r", encoding="utf-8") as f:
        all_results.update(json.load(f))
    with open(dl_results_path, "r", encoding="utf-8") as f:
        all_results.update(json.load(f))

    rows = []
    for model_name, m in all_results.items():
        family = "Machine Learning classique" if model_name in ("SVM", "Random Forest") else "Deep Learning"
        rows.append(
            {
                "Modèle": model_name,
                "Famille": family,
                "Accuracy": round(m["accuracy"], 4),
                "F1-score": round(m["f1_score"], 4),
                "Precision": round(m["precision"], 4),
                "Recall": round(m["recall"], 4),
                "AUC": round(m["auc"], 4),
            }
        )

    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT_DIR / "comparison_metrics.csv", index=False)

    # 1. Courbes ROC comparatives
    plt.figure(figsize=(8, 6))
    for model_name, m in all_results.items():
        plt.plot(m["fpr"], m["tpr"], linewidth=2, label=f"{model_name} (AUC = {m['auc']:.3f})")
    plt.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Aléatoire (AUC = 0.500)")
    plt.xlabel("Taux de Faux Positifs (FPR)")
    plt.ylabel("Taux de Vrais Positifs (TPR)")
    plt.title("Comparaison des courbes ROC (ML classique vs Deep Learning)")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "roc_curves_comparison.png", dpi=150)
    plt.close()

    # 2. Graphique en barres des 5 indicateurs
    metrics_cols = ["Accuracy", "F1-score", "Precision", "Recall", "AUC"]
    melted = df.melt(id_vars=["Modèle", "Famille"], value_vars=metrics_cols, var_name="Indicateur", value_name="Score")
    plt.figure(figsize=(10, 5.5))
    sns.barplot(data=melted, x="Indicateur", y="Score", hue="Modèle", palette="viridis")
    plt.ylim(0, 1.08)
    plt.title("Comparaison des performances : Machine Learning vs Deep Learning")
    plt.legend(loc="lower right")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "metrics_bar_comparison.png", dpi=150)
    plt.close()

    # 3. Matrices de confusion
    fig, axes = plt.subplots(2, 2, figsize=(9, 8))
    axes_flat = axes.ravel()
    for ax, (model_name, m) in zip(axes_flat, all_results.items()):
        cm = confusion_matrix(m["y_true"], m["y_pred"])
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=["Original", "Falsifié"],
            yticklabels=["Original", "Falsifié"],
            ax=ax,
        )
        ax.set_title(model_name)
        ax.set_xlabel("Prédit")
        ax.set_ylabel("Réel")
    plt.suptitle("Matrices de confusion sur le jeu de test", fontsize=13)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "confusion_matrices.png", dpi=150)
    plt.close()

    print("\n=== TABLEAU COMPARATIF FINAL (Jeu de test) ===")
    print(df.to_string(index=False))
    return df


if __name__ == "__main__":
    generate_comparison_report()

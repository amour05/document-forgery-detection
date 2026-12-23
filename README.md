# Projet 3 : Reconnaissance automatique des documents et détection de falsifications

## Problématique
Comment développer un système intelligent capable d'analyser une image de document et de détecter certaines modifications suspectes ?

## Architecture du projet
```
├── main.py                     # Script principal (exécute tout le pipeline)
├── requirements.txt            # Dépendances Python
├── src/
│   ├── config.py               # Chemins et hyperparamètres
│   ├── generate_dataset.py     # Génération de 280 images (140 originaux + 140 falsifiés)
│   ├── features.py             # Extraction : Texture, Contours, Histogrammes, Fourier (FFT)
│   ├── train_ml.py             # Entraînement & tuning : SVM et Random Forest
│   ├── train_dl.py             # Entraînement : CNN personnalisé & ResNet-18 (Transfer Learning)
│   ├── evaluate.py             # Comparaison globale (Accuracy, F1, Precision, Recall, AUC)
│   └── visualize_tampering.py  # Visualisation des zones suspectes (ELA & Grad-CAM)
├── data/                       # Généré automatiquement (original/, forged/, masks/, metadata.csv)
└── outputs/                    # Résultats, modèles sauvegardés, graphiques et visualisations
```

## Exécution
```powershell
.venv\Scripts\python.exe main.py
```

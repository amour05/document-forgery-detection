# Projet 3 : Reconnaissance automatique des documents et détection de falsifications

## Problématique
Comment développer un système intelligent capable d'analyser une image de document et de détecter certaines modifications suspectes ?

## Architecture du projet
```
├── main.py                     # Script principal (exécute tout le pipeline)
├── predict.py                  # Script d'inférence sur une image donnée
├── requirements.txt            # Dépendances Python
├── src/
│   ├── config.py               # Chemins et hyperparamètres
│   ├── generate_dataset.py     # Génération de 280 images (140 originaux + 140 falsifiés)
│   ├── features.py             # Extraction : Texture, Contours, Histogrammes, Fourier (FFT)
│   ├── train_ml.py             # Entraînement & tuning : SVM et Random Forest
│   ├── train_dl.py             # Entraînement : CNN personnalisé & ResNet-18 (Transfer Learning)
│   ├── evaluate.py             # Comparaison globale (Accuracy, F1, Precision, Recall, AUC)
│   └── visualize_tampering.py  # Visualisation des zones suspectes (ELA & Grad-CAM)
├── data/                       # Base d'images (original/, forged/, masks/, metadata.csv)
└── outputs/                    # Résultats, graphiques et visualisations
```

## Installation (pour les membres du groupe)
```powershell
git clone https://github.com/amour05/document-forgery-detection.git
cd document-forgery-detection
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
```

## Entraînement
Pour entraîner les 4 modèles en local (les poids sont enregistrés dans `outputs/models/`) :
```powershell
.venv\Scripts\python.exe -m src.train_ml
.venv\Scripts\python.exe -m src.train_dl
```
Ou pour tout ré-exécuter depuis la génération de la base jusqu'aux graphiques :
```powershell
.venv\Scripts\python.exe main.py
```

## Tester un document
```powershell
.venv\Scripts\python.exe predict.py chemin\vers\document.jpg
```
Le script affiche les prédictions des 4 modèles (`SVM`, `Random Forest`, `CNN`, `ResNet-18`) et sauvegarde une carte des zones suspectes (`ELA` + `Grad-CAM`) dans `outputs/visualizations/`.

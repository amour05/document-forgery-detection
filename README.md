# Projet 3 : reconnaissance de documents et détection de falsifications

Analyser une image de document et signaler des modifications suspectes, en comparant SVM, Random Forest, un CNN et ResNet-18 (transfer learning).

## Utilisation avec Google Colab (recommandée)

| Notebook | Rôle |
|---|---|
| [01_Entrainement_et_publication](https://colab.research.google.com/github/amour05/document-forgery-detection/blob/main/01_Entrainement_et_publication.ipynb) | Entraîne les 4 modèles et les publie sur Hugging Face |
| [02_Test_documents](https://colab.research.google.com/github/amour05/document-forgery-detection/blob/main/02_Test_documents.ipynb) | Teste des fichiers locaux ou des liens d'images, sans réentraîner |

Secrets Colab : `HF_TOKEN` (écriture pour le notebook 1) et `GITHUB_TOKEN` si le dépôt est privé (les liens ci-dessus demandent alors d'autoriser Colab à accéder à GitHub).

## Utilisation en local

```powershell
git clone https://github.com/amour05/document-forgery-detection.git
cd document-forgery-detection
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python.exe main.py                  # indexation, entraînement, évaluation
.venv\Scripts\python.exe predict.py document.jpg  # test d'une image
```

## Données

`src/normalize.py` ré-enregistre chaque image avec les mêmes réglages avant l'entraînement et la prédiction.

`data/original/` et `data/forged/` : 137 originaux et 139 falsifiés issus de documents réels (les originaux de `doc_506` et `doc_523` manquent). La séparation train/validation/test (70/15/15) se fait par paire.

Ces documents contiennent des informations personnelles : ne pas les redistribuer.

## Méthode

- **SVM et Random Forest** : texture (GLCM, LBP), contours, histogrammes, Fourier, et indices forensiques (ELA, résidu passe-haut) calculés à la résolution d'origine.
- **CNN et ResNet-18** : image à 3 canaux (ELA, passe-haut, niveaux de gris) en 224 × 224.
- **Zones suspectes** : carte ELA et Grad-CAM.

## Résultats (jeu de test, 46 images, après ré-encodage identique des deux classes)

| Modèle | Accuracy | F1 | Precision | Recall | AUC |
|---|---|---|---|---|---|
| SVM | 0,674 | 0,694 | 0,654 | 0,739 | 0,769 |
| Random Forest | 0,565 | 0,630 | 0,548 | 0,739 | 0,665 |
| CNN | à réentraîner | | | | |
| ResNet-18 | à réentraîner | | | | |

Sans ce ré-encodage, sur la même séparation : AUC 0,877 (SVM) et 0,924 (Random Forest). L'écart venait en grande partie de la façon dont les fichiers étaient enregistrés.

## Limites

- Le ré-encodage supprime l'indice de la table JPEG, mais des traces d'une compression antérieure peuvent rester dans les pixels.
- Jeu de test petit et une seule séparation : les écarts entre modèles sont incertains.
- Les scores ne permettent pas de décider de l'authenticité d'un document réel.

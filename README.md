# Classification d'émotions faciales avec la régression logistique

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UTILISATEUR/NOM-DU-DEPOT/blob/main/Projet_LogReg_Emotions.ipynb)

Projet de Machine Learning réalisé en 3e année de bachelor **Développement & Intelligence Artificielle** à l'**ECE**.

L'objectif est de reconnaître l'émotion exprimée par un visage parmi **7 catégories** (colère, dégoût, peur, joie, neutre, tristesse, surprise) avec un modèle simple et interprétable : une **régression logistique multinomiale**.

---

## Dataset

**FER2013** (Facial Expression Recognition 2013), disponible sur [Kaggle](https://www.kaggle.com/datasets/msambare/fer2013) (licence DbCL-1.0).

- environ 35 000 images de visages en niveaux de gris, 48 × 48 pixels ;
- 7 émotions : `angry`, `disgust`, `fear`, `happy`, `neutral`, `sad`, `surprise` ;
- classes déséquilibrées : *happy* a environ 16 fois plus d'images que *disgust*.

Le dataset n'est pas inclus dans ce dépôt : le notebook le télécharge automatiquement depuis Kaggle.

---

## Pipeline

```
Images JPG
   → Prétraitement (PyTorch) : niveaux de gris, 48×48, tenseurs entre 0 et 1
   → Vecteurs de 2304 valeurs (48 × 48)
   → PCA : réduction de dimension
   → Régression logistique multinomiale (paramètre C choisi par GridSearchCV)
   → Évaluation : accuracy, classification report, matrice de confusion
```

| Section du notebook | Contenu |
|---|---|
| 1 — Setup | Installation et import des bibliothèques |
| 2 — Dataset | Téléchargement de FER2013 depuis Kaggle |
| 3 — Prétraitement | Chargement PyTorch, découpage train / validation / test |
| 4 — PCA | Réduction de dimension, variance expliquée, visualisations |
| 5 — Régression logistique | Entraînement, GridSearchCV, rééquilibrage des classes |
| 6 — Évaluation | Accuracy, classification report, matrice de confusion |
| 7 — Conclusion | Analyse des résultats, limites et perspectives |

---

## Résultats

> ✏️ À compléter avec les résultats finaux du notebook.

| Modèle | Accuracy (test) | Macro F1 (test) |
|---|---|---|
| Régression logistique sur pixels + PCA | [X] % | [X] |
| [Modèle final] | [X] % | [X] |

---

## Exécuter le projet

### Option 1 — Google Colab (recommandé)

1. Cliquer sur le bouton **Open in Colab** en haut de cette page.
2. Récupérer son fichier `kaggle.json` : sur [kaggle.com](https://www.kaggle.com), *Settings → API → Create New Token*.
3. Lancer **Exécution → Tout exécuter** et envoyer `kaggle.json` quand le notebook le demande.

### Option 2 — En local

```bash
git clone https://github.com/UTILISATEUR/NOM-DU-DEPOT.git
cd NOM-DU-DEPOT
pip install -r requirements.txt
```

Placer `kaggle.json` dans `~/.kaggle/`, puis ouvrir le notebook avec Jupyter. Les cellules propres à Colab (envoi de fichier avec `google.colab`) sont à adapter.

> ⚠️ Ne jamais publier `kaggle.json` : c'est une clé secrète. Il est exclu du dépôt par le fichier `.gitignore`.

---

## Structure du dépôt

```
├── Projet_LogReg_Emotions.ipynb   # notebook complet (sections 1 à 7)
├── README.md                      # ce fichier
├── requirements.txt               # bibliothèques Python nécessaires
└── .gitignore                     # fichiers exclus du dépôt (données, clé Kaggle…)
```

---

## Technologies

- **PyTorch / torchvision** : chargement et prétraitement des images
- **scikit-learn** : PCA, régression logistique, GridSearchCV, métriques
- **NumPy, pandas** : manipulation des données
- **Matplotlib, Seaborn** : visualisations

---

## Équipe

| Membre | Partie |
|---|---|
| [Nom Prénom] | [section(s)] |

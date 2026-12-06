# Classification d'émotions faciales avec la régression logistique

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/lila58/Facial-Emotion-Classification-Machine-Learning-project-/blob/main/Projet_LogReg_Emotions.ipynb)

Projet de Machine Learning réalisé en 3e année de bachelor **Développement & Intelligence Artificielle** à l'**ECE**.

L'objectif est de reconnaître l'émotion exprimée par un visage parmi **7 catégories** (colère, dégoût, peur, joie, neutre, tristesse, surprise) avec un modèle simple et interprétable : une **régression logistique multinomiale**.

**Résultat final : 43,88 % d'accuracy sur le jeu de test** (macro F1 = 0,377), soit environ 3 fois mieux que le hasard.

---

## Dataset

**FER2013** (Facial Expression Recognition 2013), disponible sur [Kaggle](https://www.kaggle.com/datasets/msambare/fer2013) (licence DbCL-1.0).

- 28 709 images de visages dans le dossier d'entraînement, en niveaux de gris, 48 × 48 pixels ;
- 7 émotions : `angry`, `disgust`, `fear`, `happy`, `neutral`, `sad`, `surprise` ;
- classes très déséquilibrées : *happy* a environ 20 fois plus d'images que *disgust*.

Le dataset n'est pas inclus dans ce dépôt : le notebook le télécharge automatiquement depuis Kaggle.

---

## Pipeline

```
Images JPG (dossier train de FER2013)
   → Prétraitement PyTorch : niveaux de gris, 48×48, pixels entre 0 et 1
   → Nettoyage : retrait des images vides, des doublons et des images contradictoires (empreintes MD5)
   → Découpage 70 / 15 / 15 % : train / validation / test
   → Caractéristiques :
        • pixels (2304 valeurs) → PCA → 257 composantes (95 % de la variance)
        • HOG, contours du visage (900 valeurs) → standardisation → PCA → 100 composantes
        → combinaison : 357 valeurs par image
   → Régression logistique multinomiale (lbfgs, L2)
        avec GridSearchCV sur C et le niveau de rééquilibrage des classes (critère : macro F1)
   → Évaluation sur le test : accuracy, classification report, matrice de confusion
```

| Section du notebook | Contenu |
|---|---|
| 1 — Setup | Installation et import des bibliothèques |
| 2 — Dataset | Téléchargement de FER2013 depuis Kaggle |
| 3 — Prétraitement | Chargement PyTorch, nettoyage des données, découpage train / validation / test |
| 4 — PCA | Réduction de dimension, variance expliquée, projection 2D, visualisation des composantes |
| 5 — Régression logistique | Caractéristiques HOG, rééquilibrage des classes, GridSearchCV, comparaison avec le modèle « pixels seuls » |
| 6 — Évaluation | Accuracy, classification report, matrice de confusion, analyse par émotion, comparaison avec d'autres modèles |
| 7 — Conclusion | Bilan, limites et perspectives |

---

## Résultats

### Nettoyage des données

| | Images |
|---|---|
| Images vides retirées | 12 |
| Images contradictoires retirées (même image, émotions différentes) | 107 |
| Doublons retirés | 1 168 |
| **Images conservées** | **27 433** sur 28 709 |

Découpage : 19 203 images d'entraînement, 4 114 de validation, 4 116 de test. Aucune image du test n'est présente dans le train.

### Modèle final

Réglages retenus par GridSearchCV : **C = 0,1** et un **rééquilibrage moyen** des classes.

| Jeu | Accuracy | Macro F1 |
|---|---|---|
| Entraînement | 48,62 % | 0,444 |
| Validation | 43,83 % | 0,390 |
| **Test** | **43,88 %** | **0,377** |

Les scores de validation et de test sont quasiment identiques, et l'écart avec l'entraînement est faible : le modèle généralise bien.

### Apport de HOG

| Modèle (mêmes réglages) | Accuracy validation | Macro F1 validation |
|---|---|---|
| Pixels seuls (pipeline du sujet) | 35,05 % | 0,295 |
| **Pixels + HOG (modèle final)** | **43,83 %** | **0,390** |

### Comparaison avec d'autres modèles (jeu de test)

| Modèle | Accuracy | Macro F1 |
|---|---|---|
| **Régression logistique (modèle final)** | **43,88 %** | **0,377** |
| SVM linéaire | 41,96 % | 0,354 |
| Forêt aléatoire | 40,67 % | 0,297 |
| k plus proches voisins (k-NN) | 29,45 % | 0,228 |
| *Repère : toujours répondre « happy »* | *25,8 %* | — |
| *Repère : hasard* | *14,3 %* | — |

### Par émotion (jeu de test)

| Émotion | F1 |
|---|---|
| happy | 0,653 |
| surprise | 0,517 |
| neutral | 0,413 |
| sad | 0,339 |
| angry | 0,309 |
| fear | 0,275 |
| disgust | 0,133 |

Les émotions aux signes très visibles (*happy*, *surprise*) sont les mieux reconnues. Les émotions négatives (*fear*, *sad*, *angry*, *disgust*) sont souvent confondues entre elles.

### Limites

- Un modèle linéaire ne peut pas capturer les relations complexes entre les traits du visage.
- Les images sont petites (48 × 48) et en niveaux de gris, et certaines étiquettes de FER2013 sont discutables.
- HOG a été ajouté au pipeline « pixels + PCA » du sujet ; le modèle « pixels seuls » est conservé comme point de comparaison.

---

## Exécuter le projet

### Option 1 — Google Colab (recommandé)

1. Cliquer sur le bouton **Open in Colab** en haut de cette page.
2. Récupérer son fichier `kaggle.json` : sur [kaggle.com](https://www.kaggle.com), *Settings → API → Create New Token*.
3. Lancer **Exécution → Tout exécuter** et envoyer `kaggle.json` quand le notebook le demande.

L'exécution complète prend quelques minutes (la comparaison avec la forêt aléatoire est l'étape la plus longue).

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
- **scikit-learn** : PCA, régression logistique, GridSearchCV, métriques, modèles de comparaison
- **scikit-image** : caractéristiques HOG
- **NumPy, pandas** : manipulation des données
- **Matplotlib, Seaborn** : visualisations

---

## Équipe

- Jalila Ouedraogo
- Ba Hadiza Hamidou
- Djene Camara
- Djoko Steffy
- Kemayou Poungue Childeric
- Jean Claude Sibafeu

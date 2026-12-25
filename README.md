# DLCAF-Réduit : Diagnostic multimodal de maladies des plantes (Vision–Langage)

> **Implémentation allégée du framework DLCAF-LLM**
> *Inspiré de l'article : "An End-to-End Vision–Language and LLM-Driven Framework for Decision-Oriented Tomato Leaf Disease Management"* (Shafay et al.)

Ce dépôt propose une version simplifiée et reproductible du cadre **DLCAF** (Dual-Level Contrastive Alignment Framework). Il combine des **images de feuilles de tomate** et des **descriptions textuelles** de maladies pour réaliser une classification au niveau de la feuille.
Le modèle implémenté repose sur un encodeur visuel **CLIP ViT-B/16** (dernier bloc dégelé) et un encodeur textuel **CLIP gelé**, entraîné avec une perte contrastive **GDDA** (alignement global image–texte) et **LSCL** (cohérence locale entre cultures).

---

## 🏗️ Architecture du modèle

L'article original propose un pipeline complet incluant la reconnaissance vision–langage, l'agrégation spatiale et un module LLM de raisonnement pour la prise de décision. Notre implémentation se concentre sur le **cœur contrastif** : l'alignement image–texte pour la classification.

![Architecture du modèle DLCAF](docs/architecture_dlcaf_multimodale.png)

| Composant | Rôle | Détail dans ce dépôt |
|-----------|------|----------------------|
| **Encodeur visuel** | Extraire les caractéristiques de l'image | CLIP ViT-B/16 (`openai/clip-vit-base-patch16`), projection finale + dernier bloc transformer dégelés |
| **Encodeur textuel** | Encoder les descriptions de maladies | Encodeur CLIP **gelé** (aucune mise à jour) |
| **Perte GDDA** | Aligner l'image globale avec les descriptions textuelles | Similarité cosinus, température τg = 0.05, label smoothing |
| **Perte LSCL** | Assurer la cohérence entre cultures locales d'une même image | 5 crops par image, température τl = 0.07, poids λ = 0.5 |
| **Classification** | Prédire la maladie | Similarité image–prototypes textuels (par classe) |

**Différences avec l'article original :**

- L'article intègre un module LLM pour la décision et l'agrégation spatiale ; notre version se limite à la classification **image + texte** au niveau de la feuille.
- L'article :l'entraînement est réalisé sur **PlantDoc** (8 classes) et l'évaluation cross-dataset sur **AD** (4 classes) et d'autres exemples .
- Le backbone est **CLIP ViT-B/16** (identique à l'article), mais sans les composants de raisonnement aval.

---

## 📂 Datasets utilisés

| Dataset | Contenu | Utilisation dans ce projet |
|---------|---------|----------------------------|
| **PlantDoc** (Object Detection / Classification) | Images de feuilles de tomate annotées – 8 classes | **Entraînement** : les images sont copiées dans `Dataset/FullImages/<classe>` après mapping via `CLASS_MAP` |
| **AD** (Abu Dhabi Greenhouse) | 502 images, 4 classes : Healthy, Bacterial Spot, Early Blight, Mosaic Virus | **Test** : évaluation finale en cross-dataset |

**Classes cibles (entraînement, 8)** : Healthy, Bacterial Spot, Early Blight, Late Blight, Leaf Mold, Mosaic Virus, Septoria Leaf Spot, Yellow Leaf Curl.
**Classes d'évaluation (AD, 4)** : Healthy, Bacterial Spot, Early Blight, Mosaic Virus.

> ⚠️ **Important** : Les jeux de données ne sont **pas** versionnés dans ce dépôt (voir `.gitignore`). Vous devez les télécharger séparément et les placer dans `raw_data/` (ou adapter les chemins dans `prepare_data.py`).

---

## 📁 Rôle de chaque fichier

| Fichier | Description |
|---------|-------------|
| `prepare_data.py` | **Préparation des données** : parcourt les dossiers bruts (PlantDoc OD, PlantDoc classification, AD), applique le mapping des classes et copie les images dans `Dataset/FullImages/` (entraînement) et `Eval/Dataset1/` (test AD). |
| `models.py` | **Définition des modèles** : `GlobalModel` (CLIP + pertes GDDA/LSCL), `BaselineModel` (classification image seule), et les fonctions de perte associées (`GlobalLoss`, `BaselineLoss`). |
| `train_reduit.py` | **Boucle d'entraînement** : entraînement avec early stopping, sauvegarde du meilleur checkpoint, reprise possible, et génération des courbes de perte. |
| `eval_reduit.py` | **Évaluation** : calcul des métriques (accuracy, F1, matrice de confusion, rapport de classification) sur le jeu de test AD, pour les modes DLCAF et Baseline. |
| `requirements.txt` | **Dépendances Python** (PyTorch, transformers, scikit-learn, etc.). |
| `docs/` | **Résultats et figures** : rapports de classification, métriques JSON et matrices de confusion pour les modèles Baseline et DLCAF. |

---

## 📊 Résultats

Les résultats ci-dessous correspondent aux expériences sauvegardées dans `docs/`.
Le modèle a été entraîné sur les **8 classes de PlantDoc** et évalué en **cross-dataset** sur les **4 classes du jeu AD** (502 images).

### ⚙️ Configuration des expériences
*   **Backbone** : `openai/clip-vit-base-patch16`
*   **Blocs dégelés** : 1 (dernier bloc transformer + projection)
*   **Learning Rate** : 1e-5
*   **Weight Decay** : 0.01
*   **Batch Size** : 8
*   **Époques max** : 20
*   **Patience (early stopping)** : 10
*   **Poids LSCL (λ)** : 0.5
*   **Températures** : τg = 0.05, τl = 0.07

---

### 🟢 Cas 1 : Modèle DLCAF (Image + Texte)
*Fichiers de référence : `classification_report_dlcaf.txt`, `metrics_dlcaf.json`, `confusion_matrix_dlcaf.png`*

**Performances globales (Test AD) :**

| Métrique | Valeur |
| :--- | :--- |
| **Accuracy** | **0.7769** |
| **F1 weighted** | **0.7836** |
| **Precision weighted** | 0.8038 |
| **Recall weighted** | 0.7769 |

**Rapport de classification détaillé (Test AD) :**

| Classes | Precision | Recall | F1-score | Support |
| :--- | ---: | ---: | ---: | ---: |
| Bacterial Spot | 0.59 | 0.79 | 0.68 | 96 |
| Early Blight | 0.60 | 0.55 | 0.57 | 11 |
| Healthy | 0.69 | 0.78 | 0.73 | 104 |
| Mosaic Virus | 0.92 | 0.78 | 0.85 | 291 |
| **Accuracy** | | | **0.78** | **502** |
| **Macro avg** | 0.70 | 0.72 | 0.71 | 502 |
| **Weighted avg** | 0.80 | 0.78 | 0.78 | 502 |


### 🔵 Cas 2 : Baseline (Image seule)
*Fichiers de référence : `classification_report_baseline.txt`, `metrics_baseline.json`, `confusion_matrix_baseline.png`*
*Note : Même backbone CLIP ViT-B/16, mais classification directe via une tête linéaire (sans texte).*

**Performances globales (Test AD) :**

| Métrique | Valeur |
| :--- | :--- |
| **Accuracy** | **0.7012** |
| **F1 weighted** | **0.7089** |
| **Precision weighted** | 0.7651 |
| **Recall weighted** | 0.7012 |

**Rapport de classification détaillé (Test AD) :**

| Classes | Precision | Recall | F1-score | Support |
| :--- | ---: | ---: | ---: | ---: |
| Bacterial Spot | 0.82 | 0.51 | 0.63 | 96 |
| Early Blight | 0.42 | 0.91 | 0.57 | 11 |
| Healthy | 0.50 | 0.88 | 0.64 | 104 |
| Mosaic Virus | 0.86 | 0.69 | 0.77 | 291 |
| **Accuracy** | | | **0.70** | **502** |
| **Macro avg** | 0.65 | 0.75 | 0.65 | 502 |
| **Weighted avg** | 0.77 | 0.70 | 0.71 | 502 |


---

### 💡 Résumé comparatif (Test AD)

| Modèle | Accuracy | F1 weighted | Precision (w) | Recall (w) |
| :--- | :--- | :--- | :--- | :--- |
| **DLCAF (Image + Texte)** | **77.69%** | **78.36%** | **80.38%** | **77.69%** |
| **Baseline (Image seule)** | 70.12% | 70.89% | 76.51% | 70.12% |

*L'ajout de la modalité textuelle (alignement contrastif) améliore l'accuracy de +7,5 points 
et le F1-weighted de +7,4 points par rapport à la baseline image seule, confirmant l'intérêt de l'approche vision–langage sur ce jeu de test cross-dataset.*

### 4. Matrices de confusion (Test AD)

*Matrice du modèle DLCAF et de la baseline.*

![Matrice de confusion DLCAF](docs/confusion_matrix_dlcaf.png)
![Matrice de confusion baseline](docs/confusion_matrix_baseline.png)

---

## 📝 Références

**Shafay, M., Velayudhan, D., Owais, M., Hassan, T., Seneviratne, L., Hussain, I., & Werghi, N. (2026).**
*An End-to-End Vision–Language and LLM-Driven Framework for Decision-Oriented Tomato Leaf Disease Management.*
Article ScienceDirect : [S0168169926002875](https://www.sciencedirect.com/science/article/pii/S0168169926002875)
Dépôt officiel : [mshafay5/DLCAF-LLM](https://github.com/mshafay5/DLCAF-LLM)

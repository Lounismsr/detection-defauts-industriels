# Détection de défauts industriels à partir d'images

Le but est de trouver des défauts sur des pièces (trous, rayures, taches, cassures) et de dire
où ils sont. Comme les pièces abîmées sont rares, on apprend seulement à quoi ressemble une pièce
normale, et tout ce qui s'en écarte est considéré comme suspect.

Deux approches sont comparées sur 4 catégories du jeu MVTec AD :

- une **chaîne classique** : filtrage de Fourier pour les textures (`carpet`, `grid`), modèle
  moyenne / écart-type par pixel pour les objets (`bottle`, `hazelnut`), puis nettoyage de la carte
  et segmentation ;
- **PatchCore**, qui s'appuie sur un réseau déjà entraîné, sans réentraînement, sur CPU.

## Résultats

AUROC sur le test (1 = parfait, 0,5 = hasard) :

| Catégorie | Classique, image | PatchCore, image | Classique, pixel | PatchCore, pixel |
|---|---|---|---|---|
| grid | 0,985 | 0,990 | 0,91 | 0,98 |
| bottle | 0,96 | 1,000 | 0,89 | 0,98 |
| carpet | 0,81 | 0,975 | 0,91 | 0,99 |
| hazelnut | 0,71 | 1,000 | 0,83 | 0,97 |

« Image » : est-ce que la pièce a un défaut ? « Pixel » : est-ce qu'on le place au bon endroit ?
(pour `bottle` et `hazelnut`, calculé seulement sur la pièce, sans le fond).

En bref, la chaîne classique suffit pour détecter sur `grid` et `bottle`. Sur `carpet` et
`hazelnut`, PatchCore est nettement meilleur. Dans les deux cas, les contours des défauts restent
approximatifs.

## Les dossiers

```
notebooks/        les 5 étapes, à lire dans l'ordre
scripts/          deux compléments pour le rapport
resultats/        les tableaux de chiffres (CSV)
figures/          les images produites par les notebooks
rapport/          le rapport en PDF
requirements.txt  les versions des bibliothèques
```

Les images MVTec AD ne sont pas dans le dépôt (voir plus bas).

### notebooks/

| Notebook | Ce qu'on y fait | Fichier produit |
|---|---|---|
| `01_exploration_mvtec` | regarder les données : effectifs, exemples, histogrammes, spectres | `index_mvtec.csv` |
| `02_pretraitement` | égalisation, CLAHE et premier détecteur | `resultats/etape2.csv` |
| `03_fourier` | enlever la texture avec Fourier, essai de recalage des noisettes | `resultats/etape3.csv` |
| `04_restauration_segmentation` | nettoyer la carte et la transformer en masque | `resultats/etape4.csv` |
| `05_patchcore` | PatchCore et comparaison finale | `resultats/comparaison_finale.csv` |

Chaque notebook marche tout seul, sauf le 05 qui relit les résultats du 04.

### scripts/

À lancer depuis la racine du projet :

```powershell
python scripts/diagnostic_tv.py      # pourquoi la variation totale localise moins bien sur bottle
python scripts/figures_rapport.py    # refait des figures du rapport dans figures/rapport/
```

`outils_notebooks.py` n'est pas à lancer : il permet aux deux autres de réutiliser le code des
notebooks. Il repère les cellules par leur numéro, donc **ajouter ou déplacer une cellule dans les
notebooks 03 ou 04 casse les scripts**.

### resultats/

En plus des fichiers du tableau ci-dessus : `etape4_configurations.csv` (toutes les restaurations
essayées), `etape4_segmentations.csv` (les trois segmentations) et `diagnostic_tv_bottle.csv`.

## Installation

Python 3.12, pas besoin de GPU. Sous Windows :

```powershell
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Les données

1. Télécharger `carpet`, `grid`, `bottle` et `hazelnut` sur la page officielle :
   <https://www.mvtec.com/company/research/datasets/mvtec-ad>
2. Les ranger dans un dossier `mvtec_ad/` (ou `data_mvtec_ad/`) à la racine du projet.
   On peut aussi mettre les archives `.tar.xz` dans `archives/` : le notebook 01 les extrait.

```
mvtec_ad/
  carpet/
    train/good/
    test/good/
    test/<défaut>/
    ground_truth/<défaut>/*_mask.png
  grid/  bottle/  hazelnut/
```

Si les images sont ailleurs, indiquer le chemin dans la variable d'environnement `MVTEC_ROOT`.
Les dossiers `figures/` et `resultats/` sont alors créés à côté de ce dossier.

## Lancer le projet

Ouvrir les notebooks dans VS Code ou Jupyter et les exécuter dans l'ordre. Le 05 télécharge les
poids du réseau la première fois (il faut internet).

Les AUROC se retrouvent à l'identique d'une exécution à l'autre. Les temps de calcul, eux,
dépendent de la machine.

Les notebooks sont prévus pour Google Colab (données dans `MyDrive/projet_defauts/mvtec_ad`),
mais ça n'a pas été testé.

## Références et licence

- P. Bergmann et al., *MVTec AD: A comprehensive real-world dataset for unsupervised anomaly detection*, CVPR 2019.
- K. Roth et al., *Towards total recall in industrial anomaly detection*, CVPR 2022.

Les images MVTec AD sont sous licence CC BY-NC-SA 4.0 (usage non commercial). Les figures de ce
dépôt en reprennent et sont donc sous la même licence.

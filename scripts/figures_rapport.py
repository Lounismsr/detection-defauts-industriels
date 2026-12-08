"""Figures 3.3 et 6.1 à 6.5 du rapport, dessinées à leur taille d'impression (texte lisible).

Mêmes images et mêmes calculs que les notebooks 01, 03 et 04 ; seule la mise en page change.
Écrit dans figures/rapport/.
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from outils_notebooks import RACINE, cellules, preparer_etape4

os.chdir(RACINE)
SORTIE = RACINE / "figures" / "rapport"
SORTIE.mkdir(parents=True, exist_ok=True)
DATA = next(p for p in (RACINE / "mvtec_ad", RACINE / "data_mvtec_ad") if p.is_dir())
LARGEUR = 6.3                                    # pouces = largeur du texte du rapport (16 cm)
STYLE = {"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 9,
         "xtick.labelsize": 8, "ytick.labelsize": 8, "savefig.dpi": 300}
NOMS = {"metal_contamination": "metal_contam."}
CATEGORIES = ["carpet", "grid", "bottle", "hazelnut"]


def enregistrer(fig, nom):
    fig.savefig(SORTIE / nom)
    plt.close(fig)
    print("écrit :", nom)


def grille(titres, noms_lignes):
    """Grille d'images : titres sur la première ligne, nom de l'image à gauche de chaque ligne."""
    n_lig, n_col = len(noms_lignes), len(titres)
    hauteur = n_lig * (LARGEUR - 0.25) / n_col + 0.35 + (0.7 if n_col == 4 else 0)
    fig, axes = plt.subplots(n_lig, n_col, figsize=(LARGEUR, hauteur), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.02, h_pad=0.02, wspace=0.02, hspace=0.02)
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
    for ax, titre in zip(axes[0], titres):
        ax.set_title(titre)
    for ax, nom in zip(axes[:, 0], noms_lignes):
        ax.set_ylabel(NOMS.get(nom, nom))
    return fig, axes


def figure_histogrammes():
    """Figure 3.3 (calcul du notebook 01), en 2 × 2."""
    lignes = []
    for cat in CATEGORIES:
        for dossier in sorted((DATA / cat / "test").iterdir()):
            if dossier.name != "good":
                for p in sorted(dossier.glob("*.png")):
                    masque = DATA / cat / "ground_truth" / dossier.name / f"{p.stem}_mask.png"
                    lignes.append((cat, p, masque))
    lire = lambda p: np.asarray(Image.open(p).convert("L").resize((256, 256), Image.BILINEAR))
    fig, axes = plt.subplots(2, 2, figsize=(LARGEUR, 4.4), layout="constrained")
    for ax, cat in zip(axes.ravel(), CATEGORIES):
        dedans, dehors = [], []
        for _, image, masque in [x for x in lignes if x[0] == cat][:40]:
            g, m = lire(image).astype(float), lire(masque) > 127
            dedans.append(g[m])
            dehors.append(g[~m])
        for valeurs, label in [(dehors, "hors défaut"), (dedans, "dans le défaut")]:
            ax.hist(np.concatenate(valeurs), bins=64, range=(0, 255), density=True, alpha=.6, label=label)
        ax.set_title(cat)
        ax.set_xlabel("niveau de gris")
    axes[0, 0].legend()
    enregistrer(fig, "histogrammes_defaut.png")


def figure_fourier():
    """Figure 6.1 (calcul du notebook 03, grid, seuil 2,5)."""
    src, ns = cellules("03_fourier"), {}
    exec(src[2], ns)
    ns["CATEGORIES"] = ["grid"]
    for i in (3, 4, 11):
        exec(src[i], ns)
    d = ns["DONNEES"]["grid"]
    energies = np.stack([ns["energie_locale"](ns["residu_fourier"](g, 2.5)[2]) for g in d["train"]]).astype(np.float64)
    moyenne, ecart = energies.mean(), energies.std()
    idx = ns["tirer"]("grid", 0, 1)[:1] + ns["tirer_defauts_varies"]("grid", 3, 1)
    cartes = [((ns["energie_locale"](ns["residu_fourier"](d["test"][n], 2.5)[2]) - moyenne) / ecart) for n in idx]
    vmax = np.percentile(np.stack(cartes), 99.8)
    noms = ["normal" if d["y"][n] == 0 else d["meta"].type_defaut[n] for n in idx]
    fig, axes = grille(["image", "spectre et pics", "résidu", "carte d'anomalie"], noms)
    for i, (n, carte) in enumerate(zip(idx, cartes)):
        g = d["test"][n]
        F, pics, R = ns["residu_fourier"](g, 2.5)
        axes[i, 0].imshow(g, cmap="gray")
        axes[i, 1].imshow(np.log1p(np.abs(F)), cmap="magma")
        axes[i, 1].scatter(pics[:, 1], pics[:, 0], s=7, facecolors="none", edgecolors="cyan", linewidths=.35)
        axes[i, 1].set_xlabel(f"{len(pics)} pics")
        axes[i, 2].imshow(R, cmap="gray", vmin=-3 * R.std(), vmax=3 * R.std())
        axes[i, 3].imshow(carte, cmap="inferno", vmin=0, vmax=vmax)
        axes[i, 3].set_xlabel(f"score {np.percentile(carte, 99):.1f}".replace(".", ","))
        if d["y"][n] == 1:
            for j in (0, 3):
                axes[i, j].contour(d["gt"][n], colors="cyan", linewidths=.8)
    enregistrer(fig, "etape3_grid.png")


def figures_chaine():
    """Figures 6.2 à 6.5 (chaîne complète du notebook 04)."""
    ns, src = preparer_etape4(CATEGORIES)
    exec(src[12], ns)                                       # choix de la restauration sur la validation
    exec(src[16], ns)                                       # seuils et choix de la segmentation
    exec(src[19].split("def figure_chaine")[0], ns)         # fonction appliquer_chaine

    # garde-fou : on doit retrouver les configurations publiées dans les résultats
    reference = pd.read_csv("resultats/etape4.csv").set_index("categorie")
    for cat in CATEGORIES:
        sel = ns["SELECTION"][cat]
        assert sel["config"]["restauration"] == reference.restauration[cat], cat
        assert sel["segmentation"] == reference.segmentation[cat], cat

    for cat in CATEGORIES:
        d, sel = ns["DONNEES"][cat], ns["SELECTION"][cat]
        idx = ns["tirer"](cat, 0, 1)[:1] + ns["tirer_defauts_varies"](cat, 3, 1)
        details = [ns["appliquer_chaine"](cat, d["test"][n], detail=True) for n in idx]
        vmax = max(np.percentile(x["carte"], 99.7) for x in details)
        texture = cat in ns["TEXTURES"]
        noms = ["normal" if d["y"][n] == 0 else d["meta"].type_defaut[n] for n in idx]
        fig, axes = grille(["image", "résidu" if texture else "masque pièce", "carte brute",
                            "restaurée", "segmentation"], noms)
        for i, (n, x) in enumerate(zip(idx, details)):
            g = d["test"][n]
            axes[i, 0].imshow(g, cmap="gray")
            if texture:
                s = x["residu"].std()
                axes[i, 1].imshow(x["residu"], cmap="gray", vmin=-3 * s, vmax=3 * s)
            else:
                axes[i, 1].imshow(g, cmap="gray")
                axes[i, 1].contour(x["zone"], colors="yellow", linewidths=.8)
            axes[i, 2].imshow(x["raw"], cmap="inferno", vmin=0, vmax=np.percentile(x["raw"], 99.7))
            axes[i, 3].imshow(x["carte"], cmap="inferno", vmin=0, vmax=vmax)
            axes[i, 4].imshow(g, cmap="gray")
            if d["y"][n] == 1:
                axes[i, 4].contour(d["gt"][n], colors="cyan", linewidths=1)
            if x["masque"].any():
                axes[i, 4].contour(x["masque"], colors="red", linewidths=.8)
        enregistrer(fig, f"etape4_chaine_{cat}.png")


if __name__ == "__main__":
    with plt.rc_context(STYLE):
        figure_histogrammes()
        figure_fourier()
    # les cellules du notebook sont exécutées hors du contexte de style
    plt.rcParams.update(STYLE)
    figures_chaine()

"""Réutilisation des définitions des notebooks, pour ne pas les recopier dans les scripts.

Les scripts de ce dossier se lancent depuis la racine du projet :
    python scripts/figures_rapport.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")                       # pas d'affichage : on enregistre les figures

RACINE = Path(__file__).resolve().parent.parent


def cellules(nom):
    """Sources des cellules d'un notebook du dossier notebooks/."""
    nb = json.loads((RACINE / "notebooks" / f"{nom}.ipynb").read_text(encoding="utf-8"))
    return ["".join(c["source"]) for c in nb["cells"]]


def preparer_etape4(categories):
    """Exécute les définitions de l'étape 4 (chargement, validation, restauration) pour `categories`."""
    src, ns = cellules("04_restauration_segmentation"), {}
    exec(src[2], ns)                                        # imports et configuration
    ns["CATEGORIES"] = list(categories)
    exec(src[3], ns)                                        # chargement des images
    exec(src[4], ns)                                        # masque de la pièce, Fourier, modèle gaussien
    fin = "for cat in CATEGORIES:\n    preparer_categorie(cat)"
    exec(src[6].split(fin)[0] + fin, ns)                    # validation et défauts synthétiques (sans la figure)
    exec(src[8], ns)                                        # carte brute, restauration, score image
    return ns, src

"""Analyse a posteriori (section 6.3 du rapport) : variation totale et localisation sur bottle.

Utilise les masques de test pour COMPRENDRE le résultat ; aucun réglage n'en est tiré.
Écrit resultats/diagnostic_tv_bottle.csv.
"""
import os

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from outils_notebooks import RACINE, preparer_etape4

os.chdir(RACINE)
ns, _ = preparer_etape4(["bottle"])
d = ns["DONNEES"]["bottle"]
z, gt, y = d["zone_test"], d["gt"], d["y"]

brut = np.stack([ns["carte_brute"]("bottle", g, d["modele"]) for g in d["test"]])
echelle = float(np.mean([ns["carte_brute"]("bottle", g, d["modele"]) for g in d["val"]]))
cartes = {"brute": brut}
for methode in ["gaussien", "tv0.5", "tv1.0", "tv2.0"]:
    cartes[methode] = np.stack([ns["restaurer"](r, methode, "bottle", echelle) for r in brut])

lignes = []
for nom, c in cartes.items():
    defaut, sain = c[gt & z], c[~gt & z]
    scores = [ns["score_image"]("bottle", c[i], z[i]) for i in range(len(c))]
    lignes.append(dict(carte=nom,
                       auroc_image=roc_auc_score(y, scores),
                       auroc_pixel=roc_auc_score(gt[z], c[z]),
                       defaut_sous_mediane_saine=np.mean(defaut < np.median(sain))))

res = pd.DataFrame(lignes).round(3)
res.to_csv("resultats/diagnostic_tv_bottle.csv", index=False)
print(res.to_string(index=False))

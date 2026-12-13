# État des lieux des résultats FER

Établi le 2026-12-06 à partir des fichiers présents. Lecture seule : aucun test
n'a été évalué, aucun modèle exécuté et aucun fichier existant modifié. Les
chiffres sont transcrits des fichiers indiqués; les ratios arithmétiques sont
calculés à partir des effectifs listés. Les scores de test lus dans les résultats
enregistrés sont explicitement historiques.

## 1. Données, splits et augmentations

Sources : `fer2013/`, `data/split_meta.json`, `data/features.npz`,
`data/features_aug.npz`, `data/features_aug_src.npz`,
`data/features_v2.npz` et `data/features_aug_phase1_v2.npz`.

### Tableau 1 — Effectifs par classe

`split unique` = effectif dédupliqué référencé dans `split_meta.json`.
`features train/val/test/exclu` vient de `features.npz` (`split=-1` = exclu
des partitions exploitées). Les colonnes aug sont des lignes ajoutées, pas des
images originales.

| Classe | FER brut | Split unique | Split train | Features train | Val | Test | Exclu | `features_aug` | backup `features_aug` | `features_aug_src` | `features_aug_phase1_v2` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| angry | 4 953 | 4 688 | 4 506 | 4 017 | 91 | 91 | 489 | 0 | 0 | 0 | 0 |
| disgusted | 547 | 458 | 276 | 225 | 91 | 91 | 51 | 663 | 663 | 1 536 | 1 536 |
| fear | 5 121 | 4 755 | 4 573 | 4 099 | 91 | 91 | 474 | 0 | 0 | 0 | 0 |
| happy | 8 989 | 8 777 | 8 595 | 8 322 | 91 | 91 | 273 | 0 | 0 | 0 | 0 |
| neutral | 6 198 | 6 013 | 5 831 | 5 640 | 91 | 91 | 191 | 0 | 0 | 0 | 0 |
| sad | 6 077 | 5 871 | 5 689 | 4 986 | 91 | 91 | 703 | 0 | 0 | 0 | 0 |
| surprised | 4 002 | 3 190 | 3 008 | 2 832 | 91 | 91 | 176 | 0 | 0 | 0 | 0 |
| **Total** | **35 887** | **33 752** | **32 478** | **30 121** | **637** | **637** | **2 357** | **663** | **663** | **1 536** | **1 536** |

| Base de calcul | Ratio min/max |
|---|---:|
| Images FER brutes (`fer2013/`) | 547 / 8 989 = **6,09 %** |
| Split unique dédupliqué (`split_meta.json`) | 458 / 8 777 = **5,22 %** |
| Train du split avant extraction (`split_meta.json`) | 276 / 8 595 = **3,21 %** |
| Train exploitable extrait (`features.npz`) | 225 / 8 322 = **2,70 %** |
| Train extrait + `features_aug.npz` | 888 / 8 322 = **10,67 %** |
| Pool train+val avant copies CV (v1 ou v2) | 316 / 8 413 = **3,76 %** |
| Pool train+val + 1 536 copies (ratio global, pas ratio d'un pli) | 1 852 / 8 413 = **22,01 %** |

Les quatre archives d'augmentation observées ne contiennent que des copies
`disgusted`. `features_aug.npz` ne contient pas `source_idx`. Les deux archives
à 1 536 lignes ont `source_idx`; lecture des indices contre leur archive source :
**0 source de test** pour `features_aug_src.npz` et
`features_aug_phase1_v2.npz`.

### Archives : formes, version et présence

| Fichier | Formes principales | Version | Effectif / distribution |
|---|---|---|---|
| `data/features.npz` | `lm (33752,286)`, `bs (33752,52)`, `hog (33752,900)`, `pix (33752,48,48)`, `y/split/paths (33752,)` | métadonnée absente; format v1 | 33 752 lignes; split utilisable 30 121 train + 637 val + 637 test |
| `data/features_aug.npz` | `lm (663,286)`, `bs (663,52)`, `hog (663,900)`, `pix (663,48,48)`, `y (663,)` | absente | 663 disgusted; `source_idx` absent |
| `data/features_aug_backup_before_bal10.npz` | mêmes formes que `features_aug.npz` | absente | 663 disgusted; `source_idx` absent |
| `data/features_aug_src.npz` | mêmes blocs, `lm (1536,286)`; `source_idx (1536,)` | absente; format v1 | 1 536 disgusted; 0 source test |
| `data/features_v2.npz` | `lm (33752,306)`, `bs (33752,52)`, `hog (33752,900)`, `pix (33752,48,48)`, `y/split/paths (33752,)` | `v2` | mêmes effectifs/splits que `features.npz` |
| `data/features_aug_phase1_v2.npz` | `lm (1536,306)`, `bs (1536,52)`, `hog (1536,900)`, `pix (1536,48,48)`, `source_idx (1536,)` | `v2` | 1 536 disgusted; 0 source test |

`features_aug_v2.npz` est **absent**; l'archive v2 présente s'appelle
`features_aug_phase1_v2.npz`. Les archives v1 d'augmentation et `features.npz`
n'ont pas de champ de version.

## 2. Résultats CSV

Source unique : `results/all_results.csv` (31 lignes de modèles). `V/T` =
validation/test. Les nombres test sont ceux déjà sauvegardés, **historiques,
test déjà vu**; aucun test n'a été recalculé ici. Les tests à 455 exemples sont
l'ancien split (65 par classe, obsolète); les tests à 637 sont sur le split
actuel (91 par classe), mais restent des anciens runs. `absent` signifie champ
vide dans le CSV.

### Tableau 2 — Tous les runs du CSV

Macro-F1 et F1 minimal sont affichés en V/T; précision/rappel sont les
moyennes enregistrées pour le test. Taille et latence viennent respectivement
des colonnes `size_mb` et `latency_ms`.

| Run | Split / statut | Acc V/T | Macro-F1 V/T | Précision / rappel test | F1 min V | Taille MB | Latence ms |
|---|---|---:|---:|---:|---:|---:|---:|
| `lm|mlp` | ancien, obsolète; test historique déjà vu | .4703/.5341 | absent/.5305 | .5509/.5341 | absent | 1.250 | .0256 |
| `lm|rf` | ancien, obsolète; test historique déjà vu | .4681/.5143 | absent/.5067 | .5557/.5143 | absent | 11.903 | 11.7425 |
| `lm+bs|mlp` | ancien, obsolète; test historique déjà vu | .4923/.5473 | absent/.5437 | .5578/.5473 | absent | 1.357 | .0270 |
| `lm+bs|rf` | ancien, obsolète; test historique déjà vu | .4747/.5341 | absent/.5229 | .5722/.5341 | absent | 11.555 | 12.7188 |
| `lm+hog|mlp` | ancien, obsolète; test historique déjà vu | .4967/.5604 | absent/.5573 | .5607/.5604 | absent | 3.094 | .1168 |
| `lm+hog|rf` | ancien, obsolète; test historique déjà vu | .4813/.4901 | absent/.4757 | .5242/.4901 | absent | 11.109 | 12.0402 |
| `lm+bs+hog|mlp` | ancien, obsolète; test historique déjà vu | .5143/.5626 | absent/.5579 | .5598/.5626 | absent | 3.200 | .1276 |
| `lm+bs+hog|rf` | ancien, obsolète; test historique déjà vu | .4945/.5143 | absent/.4976 | .5498/.5143 | absent | 10.886 | 11.6964 |
| `pixels|cnn` | ancien, obsolète; test historique déjà vu | .4396/.4945 | absent/.4634 | .5286/.4945 | absent | 3.783 | 15.9904 |
| `mobilenetv2_u20` | ancien, obsolète; test historique déjà vu | .3407/.3407 | absent/.2806 | .2873/.3407 | absent | 21.286 | 354.0317 |
| `lm+bs+hog_aug|mlp|dense` | ancien, obsolète; test historique déjà vu | .5209/.5758 | absent/.5714 | .5706/.5758 | absent | 3.200 | .3356 |
| `lm+bs+hog_aug|mlp|pruned30` | ancien, obsolète; test historique déjà vu | .4989/.5692 | absent/.5665 | .5686/.5692 | absent | 2.101 | .2011 |
| `lm+bs+hog_aug|mlp|pruned50` | ancien, obsolète; test historique déjà vu | .5011/.5560 | absent/.5554 | .5580/.5560 | absent | 1.437 | .1289 |
| `lm+bs+hog_aug|mlp|pruned70` | ancien, obsolète; test historique déjà vu | .4989/.5516 | absent/.5496 | .5532/.5516 | absent | .826 | .1433 |
| `ensemble|lm_bs_hog_aug+pixels_cnn` | ancien, obsolète; test historique déjà vu | .0000/.5868 | .0000/.5742 | .5796/.5868 | absent | .000 | .0000 |
| `lm_aug|mlp` | split actuel; test historique déjà vu | .5243/.5526 | absent/.5385 | .5611/.5526 | absent | 1.250 | .0506 |
| `lm_aug|rf` | split actuel; test historique déjà vu | .5322/.5306 | absent/.5168 | .5738/.5306 | absent | 69.708 | 19.6175 |
| `lm+bs_aug|mlp` | split actuel; test historique déjà vu | .5369/.5479 | absent/.5344 | .5535/.5479 | absent | 1.357 | .0722 |
| `lm+bs_aug|rf` | split actuel; test historique déjà vu | .5338/.5322 | absent/.5202 | .5773/.5322 | absent | 67.955 | 17.2843 |
| `lm+hog_aug|mlp` | split actuel; test historique déjà vu | .5589/.5714 | absent/.5679 | .6037/.5714 | absent | 3.094 | .1270 |
| `lm+hog_aug|rf` | split actuel; test historique déjà vu | .5432/.5400 | absent/.5228 | .6174/.5400 | absent | 64.754 | 16.6333 |
| `lm+bs+hog_aug|mlp` | split actuel; test historique déjà vu | .5856/.5714 | absent/.5707 | .5987/.5714 | absent | 3.200 | .0880 |
| `lm+bs+hog_aug|rf` | split actuel; test historique déjà vu | .5385/.5243 | absent/.5027 | .5837/.5243 | absent | 63.384 | 16.1874 |
| `pixels_aug|cnn` | split actuel; test historique déjà vu | .5133/.5133 | absent/.4761 | .5935/.5133 | absent | 3.783 | 21.8142 |
| `mobilenetv2_u30` | split actuel; test historique déjà vu | .4097/.4364 | absent/.3870 | .5481/.4364 | absent | 23.720 | 147.8293 |
| `lm+bs+hog_reg|mlp` | split actuel; test historique déjà vu | .5981/.5950 | absent/.5933 | .6205/.5950 | absent | 1.406 | .0422 |
| `lm+bs+hog_bal|mlp` | split actuel; test historique déjà vu | .5840/.5573 | absent/.5541 | .5935/.5573 | absent | 3.200 | .1216 |
| `lm+bs+hog_maxaug|mlp` | split actuel; test historique déjà vu | .6217/.5903 | absent/.5909 | .6236/.5903 | absent | 3.200 | .1946 |
| `lm+bs+hog_p0_noaug|mlp` | split actuel; validation uniquement | .5761/absent | .5673/absent | absent/absent | .3894 | 3.200 | absent |
| `lm+bs+hog_p0_aug|mlp` | split actuel; validation uniquement | .5981/absent | .5948/absent | absent/absent | .4590 | 3.200 | absent |
| `lm+bs+hog_p0_reg|mlp` | split actuel; validation uniquement | .5730/absent | .5704/absent | absent/absent | .4550 | 1.406 | absent |

Les valeurs `0.0000` de validation/latence/taille pour la ligne ensemble sont
les zéros présents dans le CSV, pas des mesures de validation interprétables.
Pour les runs autres que `_p0_*`, le macro-F1 de validation et le F1 minimal
de validation sont **absents** du CSV.

## 3. Phase 0 : validation uniquement

Sources : `results/p0_noaug.log`, `results/p0_aug.log`,
`results/p0_reg.log*`, `results/all_results.csv` et les trois historiques
`results/hist_lm_bs_hog_p0_*.json`. Les champs test sont absents; aucune
évaluation test n'a été faite dans ces runs.

| Run | Macro-F1 val | F1 min val | Classe min | Durée log | Époques exécutées | Meilleure val-loss (époque) |
|---|---:|---:|---|---:|---:|---:|
| `_p0_noaug` | .5673 | .3894 | disgusted | 260.85 s | 40/40 | 1.4375 (10) |
| `_p0_aug` | .5948 | .4590 | sad | 183.76 s | 40/40 | 1.3535 (10) |
| `_p0_reg` | .5704 | .4550 | sad | 268.16 s | 33/40, arrêt anticipé | 1.3493 (23) |

### Tableau 3 — F1, précision et rappel par classe

Les trois runs Phase 0 n'enregistrent par classe que le F1 de validation;
précision/rappel par classe sont absents des logs. La ligne historique suivante
vient de `results/evaluate_report.txt` (ancien test, 455 exemples; déjà vu).

| Modèle / split | Mesure | angry | disgusted | fear | happy | neutral | sad | surprised |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `_p0_noaug`, validation | F1 | .5572 | .3894 | .4503 | .7560 | .5556 | .4796 | .7831 |
| `_p0_aug`, validation | F1 | .5759 | .5231 | .4865 | .7707 | .5577 | .4590 | .7907 |
| `_p0_reg`, validation | F1 | .5174 | .5197 | .4654 | .7477 | .5482 | .4550 | .7394 |
| `lm_bs_hog_aug mlp`, ancien test | Précision | .444 | .758 | .408 | .808 | .444 | .381 | .750 |
| `lm_bs_hog_aug mlp`, ancien test | Rappel | .492 | .723 | .308 | .908 | .492 | .369 | .738 |
| `lm_bs_hog_aug mlp`, ancien test | F1 | .467 | .740 | .351 | .855 | .467 | .375 | .744 |

Les 24 fichiers `results/perclass_*.png` sont des graphiques précision/rappel/F1
sans étiquettes numériques sur les barres; leurs valeurs exactes par classe sont
**absentes** des fichiers tabulaires. Elles ne sont donc pas retranscrites comme
des chiffres exacts. Aucun graphique `perclass_*_p0_*.png` n'est présent.

## 4. Historiques d'apprentissage

Source : tous les `results/hist_*.json` présents. `gap` = perte validation
finale moins perte train finale; `Δ val` = perte validation finale moins sa
meilleure valeur. Une valeur positive indique que la perte finale est au-dessus
du minimum historique, sans constituer à elle seule une preuve statistique de
surapprentissage.

| Historique | Époques | Loss train/val finale | Gap val-train | Meilleure val loss (époque) | Δ val finale-min | Meilleure époque val-F1 |
|---|---:|---:|---:|---:|---:|---:|
| `hist_best_depth_mlp.json` | 30 | .6146/1.6159 | 1.0013 | 1.4802 (6) | .1357 | 17 |
| `hist_lm_aug_mlp.json` | 40 | 1.2221/1.4052 | .1831 | 1.4042 (38) | .0010 | 22 |
| `hist_lm_bs_aug_mlp.json` | 40 | 1.1503/1.4167 | .2664 | 1.4078 (31) | .0089 | 27 |
| `hist_lm_bs_hog_aug_mlp.json` | 25 | .6560/1.4403 | .7844 | 1.3708 (10) | .0695 | 23 |
| `hist_lm_bs_hog_bal_mlp.json` | 20 | .7184/1.4497 | .7313 | 1.3710 (10) | .0787 | 17 |
| `hist_lm_bs_hog_maxaug_mlp.json` | 60 | .6299/1.4347 | .8047 | 1.3579 (11) | .0768 | 34 |
| `hist_lm_bs_hog_mlp.json` | 40 | .5763/1.6587 | 1.0824 | 1.4619 (6) | .1968 | 13 |
| `hist_lm_bs_hog_p0_aug_mlp.json` | 40 | .6645/1.4378 | .7733 | 1.3535 (10) | .0842 | 36 |
| `hist_lm_bs_hog_p0_noaug_mlp.json` | 40 | .5962/1.4854 | .8893 | 1.4375 (10) | .0479 | 36 |
| `hist_lm_bs_hog_p0_reg_mlp.json` | 33 | .8993/1.3626 | .4632 | 1.3493 (23) | .0132 | 31 |
| `hist_lm_bs_hog_reg_mlp.json` | 32 | .9162/1.3368 | .4206 | 1.3230 (22) | .0139 | 20 |
| `hist_lm_bs_mlp.json` | 40 | 1.1901/1.5150 | .3249 | 1.4918 (22) | .0232 | 37 |
| `hist_lm_hog_aug_mlp.json` | 22 | .7203/1.4455 | .7252 | 1.3948 (7) | .0508 | 13 |
| `hist_lm_hog_mlp.json` | 40 | .6042/1.6546 | 1.0504 | 1.4785 (5) | .1762 | 20 |
| `hist_lm_mlp.json` | 40 | 1.2853/1.5045 | .2192 | 1.5029 (26) | .0015 | 32 |
| `hist_mobilenetv2_u20.json` | 10 | 1.4397/1.7633 | .3236 | 1.6889 (8) | .0743 | 8 |
| `hist_mobilenetv2_u20_phase1.json` | 5 | 1.7246/1.7994 | .0749 | 1.7825 (4) | .0169 | 4 |
| `hist_mobilenetv2_u30.json` | 28 | 1.0018/1.7581 | .7564 | 1.7367 (22) | .0214 | 22 |
| `hist_mobilenetv2_u30_phase1.json` | 8 | 1.3737/2.0104 | .6367 | 1.9296 (2) | .0808 | 2 |
| `hist_pixels_aug_cnn.json` | 30 | 1.1850/1.5325 | .3475 | 1.4990 (26) | .0335 | 29 |
| `hist_pixels_cnn.json` | 30 | 1.4725/1.5799 | .1073 | 1.4949 (27) | .0850 | 27 |

Les logs Phase 0 noaug et aug affichent explicitement `possible overfitting`.
Les deux ont une perte train finale nettement inférieure à la validation, avec
la validation-loss finale respectivement .0479 et .0842 au-dessus de son
minimum. Pour `_p0_reg`, l'arrêt anticipé se fait après 33 époques; aucun
avertissement explicite de surapprentissage n'est présent dans son log.

## 5. Matrices de confusion

Sources : `results/evaluate_report.txt` et les fichiers
`results/cm_*.png` (27 images). Les matrices ont été consultées comme résultats
déjà sauvegardés; elles ne résultent pas d'une nouvelle prédiction. Les
pourcentages de la matrice sont normalisés par classe réelle et arrondis dans
l'image.

### Tableau 4 — Confusions les plus visibles

| Source / split | Confusion | Effectif ou taux affiché |
|---|---|---:|
| `evaluate_report.txt`, ancien test | sad → neutral | 16 (25 % des sad) |
| `evaluate_report.txt`, ancien test | neutral → sad | 16 (25 % des neutral) |
| `evaluate_report.txt`, ancien test | fear → sad | 11 (17 % des fear) |
| `evaluate_report.txt`, ancien test | fear → angry | 11 (17 % des fear) |
| `evaluate_report.txt`, ancien test | sad → angry | 10 (15 % des sad) |
| `evaluate_report.txt`, ancien test | surprised → fear | 9 (14 % des surprised) |
| `cm_lm_bs_hog_aug_mlp.png`, split actuel historique | sad → neutral | 0.25 affiché |
| `cm_lm_bs_hog_aug_mlp.png`, split actuel historique | disgusted → angry | 0.19 affiché |
| `cm_lm_bs_hog_aug_mlp.png`, split actuel historique | fear → sad | 0.20 affiché |
| `cm_lm_bs_hog_reg_mlp.png`, split actuel historique | fear → sad | 0.29 affiché |
| `cm_lm_bs_hog_reg_mlp.png`, split actuel historique | disgusted → angry | 0.20 affiché |

Les valeurs issues des deux matrices du split actuel sont des scores de test
antérieurs déjà vus; elles ne doivent pas être interprétées comme une nouvelle
évaluation. Aucune matrice
Phase 0 n'est enregistrée. Les 24 images `perclass_*.png` montrent aussi des
barres de précision/rappel/F1, sans nombres précis inscrits.

Inventaire des images de confusion : `cm_ensemble.png`,
`cm_lm_aug_mlp.png`, `cm_lm_aug_rf.png`, `cm_lm_bs_aug_mlp.png`,
`cm_lm_bs_aug_rf.png`, `cm_lm_bs_hog_aug_mlp.png`,
`cm_lm_bs_hog_aug_pruned30.png`, `cm_lm_bs_hog_aug_pruned50.png`,
`cm_lm_bs_hog_aug_pruned70.png`, `cm_lm_bs_hog_aug_rf.png`,
`cm_lm_bs_hog_bal_mlp.png`, `cm_lm_bs_hog_maxaug_mlp.png`,
`cm_lm_bs_hog_mlp.png`, `cm_lm_bs_hog_reg_mlp.png`,
`cm_lm_bs_hog_rf.png`, `cm_lm_bs_mlp.png`, `cm_lm_bs_rf.png`,
`cm_lm_hog_aug_mlp.png`, `cm_lm_hog_aug_rf.png`, `cm_lm_hog_mlp.png`,
`cm_lm_hog_rf.png`, `cm_lm_mlp.png`, `cm_lm_rf.png`,
`cm_mobilenetv2_u20.png`, `cm_mobilenetv2_u30.png`,
`cm_pixels_aug_cnn.png`, `cm_pixels_cnn.png`.

Inventaire des graphiques par classe : `perclass_ensemble.png`,
`perclass_lm_aug_mlp.png`, `perclass_lm_aug_rf.png`,
`perclass_lm_bs_aug_mlp.png`, `perclass_lm_bs_aug_rf.png`,
`perclass_lm_bs_hog_aug_mlp.png`, `perclass_lm_bs_hog_aug_rf.png`,
`perclass_lm_bs_hog_bal_mlp.png`, `perclass_lm_bs_hog_maxaug_mlp.png`,
`perclass_lm_bs_hog_mlp.png`, `perclass_lm_bs_hog_reg_mlp.png`,
`perclass_lm_bs_hog_rf.png`, `perclass_lm_bs_mlp.png`,
`perclass_lm_bs_rf.png`, `perclass_lm_hog_aug_mlp.png`,
`perclass_lm_hog_aug_rf.png`, `perclass_lm_hog_mlp.png`,
`perclass_lm_hog_rf.png`, `perclass_lm_mlp.png`, `perclass_lm_rf.png`,
`perclass_mobilenetv2_u20.png`, `perclass_mobilenetv2_u30.png`,
`perclass_pixels_aug_cnn.png`, `perclass_pixels_cnn.png`.

## 6. Ce qui est établi / ce qui est dans le bruit

- Selon `data/split_meta.json` et `data/features.npz`, validation et test ont
  chacun **91 images par classe**. Rappel d'incertitude demandé : environ
  **±3 points globalement** et **±10 points par classe**; ce n'est pas un IC
  calculé dans les fichiers présents.
- En Phase 0, l'augmentation fait passer le F1 validation de `disgusted` de
  .3894 à .5231 (+.1337), mais le macro-F1 passe de .5673 à .5948 (+.0275),
  gain décrit dans `REPORT.md` comme étant dans le bruit et non établi par CV/IC.
- `_p0_aug` baisse le F1 validation de `sad` de .4796 à .4590 (-.0206).
  `reg` ne dépasse pas `aug` en macro-F1 validation (.5704 contre .5948).
- Les tests du CSV sont des historiques déjà consultés; il n'existe pas ici de
  test final du modèle retenu.
- Aucun modèle n'est retenu à l'issue de Phase 0 (`REPORT.md`).

## 7. Logs, état des phases et incohérences

| Élément | État observé |
|---|---|
| `results/p0_noaug.log`, `p0_aug.log`, `p0_reg.log*` | Trois runs terminés; métriques de validation présentes, aucun test demandé. Les durées et époques sont dans les logs. |
| `gen_aug_src.log` | Génération terminée; 1 536 lignes et `source_idx` inscrits dans le log. |
| `gen_aug_v2.log` | Génération terminée; 1 536 lignes inscrites dans le log; archive v2 présente avec métadonnées. |
| `cv_v1.log`, `cv_v2.log` | Logs s'arrêtant sur l'initialisation TensorFlow/XLA/GPU; aucun résumé de pli, bootstrap, décision de rétention ou métrique de CV. CV interrompues/incomplètes; résultat **absent**. |
| `results/p1_cv_bootstrap.json` | Absent. |
| `REPORT.md`, Phase 1 | Protocole et seuils décrits; aucun résultat effectif de CV. |
| Phase 2 | `features_v2.npz` et l'archive augmentée v2 sont présents; modèle entraîné v2 **absent**. |
| Test final | Non évalué; résultat **absent**. |

Incohérences à noter :

1. `split_meta.json` nomme `raw_counts` les comptes qui totalisent 33 752 et
   correspondent aux fichiers après déduplication. Les fichiers FER bruts
   totalisent 35 887; `n_removed_dup=2135`, et 35 887 - 2 135 = 33 752.
2. `REPORT.md`, section 8, affirme que « no training command has been
   executed », puis donne les trois résultats Phase 0. Les logs Phase 0
   confirment que les entraînements ont bien eu lieu; cette phrase est obsolète.
3. Le rapport donne les effectifs bruts (35 887) et le split dédupliqué;
   le décalage avec `split_meta.raw_counts` vient du sens ambigu du champ,
   pas d'un total de partition manquant.
4. `features_aug_src.npz` et `features_aug.npz` n'ont pas de métadonnée de
   version; `features_aug_phase1_v2.npz` est explicitement v2. Le nom
   `features_aug_v2.npz` est absent.
5. Les valeurs d'accuracy/macro-F1 test CSV pour les runs actuels et anciens
   proviennent de partitions de taille différente (637 contre 455); elles ne
   sont pas directement comparables sans tenir compte du split.

## 8. Modèles et webcam

`webcam.py` sélectionne d'abord `models/best_depth_mlp.npz` avec
`models/best_depth_mlp_pre.pkl` si les deux existent. Il ne consulte
`models/best_mlp.json` qu'en repli; il ne choisit donc pas par défaut le run
indiqué dans ce JSON. `best_mlp.json` pointe actuellement sur
`lm+bs+hog`, suffixe `_maxaug`, `val_acc=0.6216640502354788`
(valeur du fichier JSON). La famille `best_depth_mlp` est un artefact séparé,
daté du 2026-12-04 dans l'inventaire ci-dessous; elle n'est pas un modèle
Phase 0 retenu. Aucun nom de modèle v2 n'apparaît dans `models/`.

Inventaire de tous les fichiers présents dans `models/` (taille en octets,
mtime local provenant du système de fichiers) :

| Fichier | Octets | Modifié |
|---|---:|---|
| `best_depth_mlp.keras` | 4686318 | 2026-12-04 19:52 |
| `best_depth_mlp.npz` | 1540780 | 2026-12-04 19:52 |
| `best_depth_mlp_pre.pkl` | 10372 | 2026-12-04 19:52 |
| `best_mlp.json` | 72 | 2026-12-05 23:09 |
| `best_mlp_backup_before_bal10.json` | 72 | 2026-12-06 13:23 |
| `face_landmarker.task` | 3758596 | 2026-12-04 19:52 |
| `lm_aug_mlp.keras` | 3841813 | 2026-12-05 16:04 |
| `lm_aug_mlp.npz` | 1250436 | 2026-12-05 16:04 |
| `lm_aug_mlp_pre.pkl` | 2583 | 2026-12-05 15:59 |
| `lm_aug_rf_pre.pkl` | 2583 | 2026-12-05 16:04 |
| `lm_bs_aug_mlp.keras` | 4161303 | 2026-12-05 16:10 |
| `lm_bs_aug_mlp.npz` | 1356932 | 2026-12-05 16:10 |
| `lm_bs_aug_mlp_pre.pkl` | 3083 | 2026-12-05 16:05 |
| `lm_bs_aug_rf_pre.pkl` | 3083 | 2026-12-05 16:10 |
| `lm_bs_hog_aug_dense.npz` | 3200132 | 2026-12-04 19:52 |
| `lm_bs_hog_aug_mlp.keras` | 9690908 | 2026-12-05 16:18 |
| `lm_bs_hog_aug_mlp.npz` | 3200132 | 2026-12-05 16:18 |
| `lm_bs_hog_aug_mlp_pre.pkl` | 10372 | 2026-12-05 16:15 |
| `lm_bs_hog_aug_mlp_pruned30.keras` | 6384355 | 2026-12-04 19:52 |
| `lm_bs_hog_aug_mlp_pruned50.keras` | 4388201 | 2026-12-04 19:52 |
| `lm_bs_hog_aug_mlp_pruned70.keras` | 2548710 | 2026-12-04 19:52 |
| `lm_bs_hog_aug_pruned30.npz` | 2100792 | 2026-12-04 19:52 |
| `lm_bs_hog_aug_pruned30_nofinetune.npz` | 2100792 | 2026-12-04 19:52 |
| `lm_bs_hog_aug_pruned50.npz` | 1437316 | 2026-12-04 19:52 |
| `lm_bs_hog_aug_pruned50_nofinetune.npz` | 1437316 | 2026-12-04 19:52 |
| `lm_bs_hog_aug_pruned70.npz` | 826064 | 2026-12-04 19:52 |
| `lm_bs_hog_aug_pruned70_nofinetune.npz` | 826064 | 2026-12-04 19:52 |
| `lm_bs_hog_aug_rf_pre.pkl` | 10372 | 2026-12-05 16:19 |
| `lm_bs_hog_bal10_mlp_pre.pkl` | 10372 | 2026-12-06 13:23 |
| `lm_bs_hog_bal_mlp.npz` | 3200132 | 2026-12-05 20:47 |
| `lm_bs_hog_bal_mlp_pre.pkl` | 10372 | 2026-12-05 20:45 |
| `lm_bs_hog_maxaug_mlp.npz` | 3200132 | 2026-12-05 23:09 |
| `lm_bs_hog_maxaug_mlp_pre.pkl` | 10372 | 2026-12-05 23:01 |
| `lm_bs_hog_mlp.npz` | 3200132 | 2026-12-04 19:52 |
| `lm_bs_hog_mlp_pre.pkl` | 10372 | 2026-12-04 19:52 |
| `lm_bs_hog_p0_aug_mlp.keras` | 9690906 | 2026-12-06 19:53 |
| `lm_bs_hog_p0_aug_mlp.npz` | 3200132 | 2026-12-06 19:53 |
| `lm_bs_hog_p0_aug_mlp_pre.pkl` | 10372 | 2026-12-06 19:50 |
| `lm_bs_hog_p0_noaug_mlp.keras` | 9690906 | 2026-12-06 19:46 |
| `lm_bs_hog_p0_noaug_mlp.npz` | 3200132 | 2026-12-06 19:46 |
| `lm_bs_hog_p0_noaug_mlp_pre.pkl` | 10372 | 2026-12-06 19:42 |
| `lm_bs_hog_p0_reg_mlp.keras` | 4276651 | 2026-12-06 20:32 |
| `lm_bs_hog_p0_reg_mlp.npz` | 1405612 | 2026-12-06 20:32 |
| `lm_bs_hog_p0_reg_mlp_pre.pkl` | 10372 | 2026-12-06 20:28 |
| `lm_bs_hog_reg_mlp.keras` | 4276651 | 2026-12-05 17:15 |
| `lm_bs_hog_reg_mlp.npz` | 1405612 | 2026-12-05 17:15 |
| `lm_bs_hog_reg_mlp_pre.pkl` | 10372 | 2026-12-05 17:11 |
| `lm_bs_hog_rf_pre.pkl` | 10372 | 2026-12-04 19:52 |
| `lm_bs_mlp.keras` | 4161389 | 2026-12-04 19:52 |
| `lm_bs_mlp.npz` | 1356932 | 2026-12-04 19:52 |
| `lm_bs_mlp_pre.pkl` | 3083 | 2026-12-04 19:52 |
| `lm_bs_rf_pre.pkl` | 3083 | 2026-12-04 19:52 |
| `lm_hog_aug_mlp.keras` | 9371420 | 2026-12-05 16:14 |
| `lm_hog_aug_mlp.npz` | 3093636 | 2026-12-05 16:14 |
| `lm_hog_aug_mlp_pre.pkl` | 9876 | 2026-12-05 16:11 |
| `lm_hog_aug_rf_pre.pkl` | 9876 | 2026-12-05 16:14 |
| `lm_hog_mlp.npz` | 3093636 | 2026-12-04 19:52 |
| `lm_hog_mlp_pre.pkl` | 9876 | 2026-12-04 19:52 |
| `lm_hog_rf_pre.pkl` | 9876 | 2026-12-04 19:52 |
| `lm_mlp.keras` | 3841898 | 2026-12-04 19:52 |
| `lm_mlp.npz` | 1250436 | 2026-12-04 19:52 |
| `lm_mlp_pre.pkl` | 2583 | 2026-12-04 19:52 |
| `lm_rf_pre.pkl` | 2583 | 2026-12-04 19:52 |
| `pixels_aug_cnn.keras` | 3783362 | 2026-12-05 16:38 |
| `pixels_cnn.keras` | 3783495 | 2026-12-04 19:52 |

## 9. Git

`git log --oneline` :

```text
673dfc0 features v2 source-only
801129d verif ratio par pli
f2853a8 fix worker cv_eval
5e8c6b1 phase 1 plan cv
a7d1f53 fin phase 0
f9ad01a rapport phase 0
8844a09 protocole test
3947ce7 avant agent
```

Le `git status --short` avant création de ce rapport ne montrait aucun fichier
suivi modifié; il montrait ces éléments non suivis, laissés intacts :

```text
?? Rapport_Analyse_Resultats_FER2013.pdf
?? Rapport_Analyse_Resultats_FER2013.tex
?? Rapport_Projet_FER2013_Protocole_CV.pdf
?? __pycache__/
?? cv_v1.log
?? cv_v2.log
?? data/
?? fer2013/
?? gen_aug_src.log
?? gen_aug_v2.log
?? models/
?? results/
```

Après création, `results/etat_des_lieux.md` est le seul nouveau fichier autorisé
et apparaîtra lui aussi comme non suivi tant qu'il n'est pas ajouté à Git.

## 10. Ce qui manque et prochaines étapes possibles à froid

- CV v1 et v2 complètes et résultats bootstrap : **absents**; les logs présents
  sont interrompus avant les métriques.
- Comparaison v1/v2 sur validation, modèles v2 et décision de rétention :
  **absents**.
- Test final unique du modèle retenu : **absent**; aucun modèle retenu à ce jour.
- Tables exactes de précision/rappel par classe pour les runs récents :
  **absentes**; graphiques seuls pour la plupart des runs.

Étapes possibles à froid, non exécutées :
1. Corriger le libellé `raw_counts` de `split_meta.json` et la phrase obsolète de `REPORT.md`.
2. Récupérer les logs de CV complets et confirmer s'ils ont produit des résultats.
3. Compléter les métriques par classe depuis des prédictions déjà enregistrées, sans relancer de run.
4. Comparer les archives v1/v2 et leurs métadonnées avant toute décision d'entraînement.
5. Réserver le test à une seule évaluation finale après sélection sur validation/CV.

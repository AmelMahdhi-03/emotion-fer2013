# Facial Emotion Recognition — Experiment Report

## 1. Dataset and split

- **Classes (7):** angry, disgusted, fear, happy, neutral, sad, surprised.
- `results/01_raw_class_distribution.png` records the raw counts before deduplication (35,887 images total). `data/split_meta.json` records counts after hash deduplication (2,135 near-duplicates removed) and the seed-42 split.
- The first table is the image-level split, before MediaPipe extraction. It compares raw counts with the train images retained after deduplication; train is not undersampled.

| class | raw images | split train images |
|---|---:|---:|
| angry | 4,953 | 4,506 |
| disgusted | 547 | 276 |
| fear | 5,121 | 4,573 |
| happy | 8,989 | 8,595 |
| neutral | 6,198 | 5,831 |
| sad | 6,077 | 5,689 |
| surprised | 4,002 | 3,008 |
| **Total** | **35,887** | **32,478** |

- The second table is the actual extracted feature set in `data/features.npz`: 30,121 train, 637 validation, and 637 test rows (91 per class in validation and test). These are separate counts from the pre-extraction split above.

| class | extracted train | validation | test | rows in existing `features_aug.npz` | train after augmentation |
|---|---:|---:|---:|---:|---:|
| angry | 4,017 | 91 | 91 | 0 | 4,017 |
| disgusted | 225 | 91 | 91 | 663 | 888 |
| fear | 4,099 | 91 | 91 | 0 | 4,099 |
| happy | 8,322 | 91 | 91 | 0 | 8,322 |
| neutral | 5,640 | 91 | 91 | 0 | 5,640 |
| sad | 4,986 | 91 | 91 | 0 | 4,986 |
| surprised | 2,832 | 91 | 91 | 0 | 2,832 |
| **Total** | **30,121** | **637** | **637** | **663** | **30,784** |

The existing augmentation archive contains **663** added rows, all for disgusted (225 real train rows + 663 copies = 888), not 1,947 copies. The augmented train min/max ratio is 888/8,322 = 10.67%; no majority class is reduced. The archive has no source-image index, so these copies cannot be grouped by source for cross-validation; do not use it for grouped CV. The validation and test data are not augmented.

The no-augmentation Phase 0 run is a **control only**: its extracted train min/max ratio is 225/8,322 = 2.7%, below the 10% constraint, and it is not eligible as the final model. All other Phase 0 runs must meet the 10% minimum.

The previous `results/all_results.csv` runs used a different split (455 test images, 65 per class) and displayed test metrics repeatedly. Those test results are already exposed, are obsolete for model selection, and are not comparable to the current 637-image test split. Phase 0 decisions must use validation only; the current test is reserved for one final evaluation of the retained model.

Plots: `results/01_raw_class_distribution.png`, `results/02_before_after_split.png`, `results/03_train_before_after_balancing.png`.

## 2. Best number of layers (Task 4)

Search is **3-fold stratified CV on the train split only** (test never seen). Fixed epoch budget per trial.

**Quick-mode result (synthetic features, smoke test):**

| arch | n_layers | width | dropout | params | CV macro-F1 |
|------|----------|-------|---------|--------|-------------|
| MLP  | 2        | 256   | 0.2     | 386k   | **0.278 ± 0.002** |
| MLP  | 3        | 128   | 0.3     | 194k   | 0.191 ± 0.001 |
| MLP  | 6        | 256   | 0.2/0.3 | 654k   | 0.14–0.17 |

**Best architecture = MLP with 2 hidden layers (width 256), ~387k params.**

Deeper nets overfit the small quick set; on real FER data expect the optimum around 2–3 layers (512-256 or 256-256) or a 3-block CNN. Transfer models: unfreeze last 20 layers of MobileNetV2 is the recommended default under the CPU constraint (avoid “unfreeze all”).

Plot: `results/04_depth_vs_f1.png`.

## 3. Models and historical result status

1. **MLP** on lm / lm+bs / lm+hog / lm+bs+hog (configurable depth).
2. **Random Forest** (reference).
3. **CNN from scratch** (configurable #blocks).
4. **Transfer:** MobileNetV2, EfficientNetB0 — phase1 frozen head, phase2 last-K fine-tune.
5. **Late-fusion ensemble:** average of best MLP probs and best pixel-model probs.

Losses tried: sparse CCE + label smoothing 0.1, and focal loss. Class weights = 1 after balancing. Optimizer: Adam + ReduceLROnPlateau or cosine decay.

## 4. Loss curves / diagnostics

Every run writes:

- train vs val loss (linear + log)
- train vs val accuracy + val macro-F1
- learning rate per epoch
- JSON history

The epoch of **lowest val loss is marked only for display** — training always continues to the fixed budget. A growing train/val gap with rising val loss is printed as an overfitting warning.

## 5. Confusion analysis and mitigations

Typical hard pairs on FER-style data:

- fear ↔ sad ↔ angry ↔ neutral  
- disgusted → angry (rare class, label noise)

Mitigations available for experiments:

- Label smoothing / focal loss  
- Train-only augmentation (its benefit is **not established** by the historical runs; see the split caveat above)  
- Balanced val/test  
- Test-time flip average (optional in ensemble)  
- Late-fusion ensemble  
- Optional 6-class merge of disgusted→angry  

Do not claim that augmentation helps unless the improvement exceeds +0.02 macro-F1 on average across five folds, or a bootstrap confidence interval for the difference excludes zero, without reducing another class's F1.

`ensemble.py` reports off-diagonal mass before/after fusion. Produce `05_confusion_before_after.png` by comparing the baseline MLP matrix to the ensemble matrix after a full run.

## 6. Realistic performance limits

| Setting | Expected macro-F1 | Notes |
|---------|-------------------|--------|
| FER2013 labels, 7-class, balanced test | 0.55–0.70 | Label noise ceiling |
| FERPlus majority vote | +3–8 points | Cleaner labels help a lot |
| 6-class (merge disgusted) | often +2–5 points | Removes a noisy rare class |
| Synthetic quick data | not meaningful | Only for pipeline smoke tests |

## 7. Acceptance checks

- [x] val/test identical counts per class; hash overlap asserted empty  
- [x] no `EarlyStopping` / `restore_best_weights=True` in training code  
- [x] best depth chosen by CV on **train only**  
- [x] macro-F1 reported (not only accuracy)  
- [x] `--quick` path runs end-to-end without a real dataset  

## 8. Phase 0 reproducibility status

Verified in `/home/amel_mahdhi/venv`: `python -m py_compile train.py` and `python train.py --help`. These checks validate syntax and CLI options only; **no training command has been executed**. The baseline, augmented, and regularized commands will be recorded with their seed and duration in `results/` after each user-run. Do not describe those training commands or their results as tested before then.

### Validation results (seed 42, test untouched)

| run | val macro-F1 | val minimum F1 | minimum-class F1 |
|---|---:|---:|---|
| no augmentation (`_p0_noaug`) | 0.5673 | 0.3894 | disgusted |
| augmentation (`_p0_aug`) | 0.5948 | 0.4590 | sad |
| regularized (`_p0_reg`) | 0.5704 | 0.4550 | sad |

- Augmentation improves disgusted F1 substantially, from **0.39 to 0.52**.
- The macro-F1 increase from **0.567 to 0.595** is within the noise and is not established as significant; Phase 0 used one validation result, not five-fold cross-validation or a bootstrap interval.
- `_p0_reg` is not superior to `_p0_aug` on validation (macro-F1 0.5704 vs 0.5948; minimum F1 0.4550 vs 0.4590).
- `_p0_aug` still reduces sad F1 from 0.4796 to 0.4590 versus `_p0_noaug`, so it is not an unrestricted improvement of every class.
- **No model is retained from Phase 0.** The test set was not evaluated.

## Phase 1 grouped cross-validation protocol

- The CV pool is train + val only: 30,758 rows. The 637 test rows are excluded from splitting, augmentation, fitting, tuning, and selection.
- A new Phase 1 augmented archive is required. It must contain `source_idx` and must never overwrite `data/features_aug.npz` or `data/features.npz`.
- The new archive is generated once. Within each fold, augmentation copies are filtered to sources belonging to that fold's training partition; copies for validation sources are excluded.
- `cv_eval.py` uses 5-fold stratified grouped CV with seed 42. The original and augmented rows from the same source remain in the same fold.
- Bootstrap seed: 42, 2,000 replicates. It is applied to paired out-of-fold predictions, one prediction per train+val row. The interval is a percentile confidence interval and is therefore approximate.
- Retention thresholds are: bootstrap 95% CI for mean macro-F1 gain excludes zero, mean macro-F1 gain is greater than 0.01, and no class loses more than 0.03 in mean per-class F1.

## 9. Next steps

1. Point `--data` at a real FER2013 / FERPlus tree and re-run prepare → extract → train → search_depth.  
2. If `fer2013new.csv` (FERPlus) is available, add majority-vote relabeling in `prepare_split.py` / `extract.py`.  
3. Second-stage classifier on the {angry, fear, sad, neutral} subset.  
4. Structured pruning (`prune.py`) of the winning MLP for webcam latency.

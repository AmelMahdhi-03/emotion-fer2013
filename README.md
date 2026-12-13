# Fast facial-emotion recognition (improved pipeline)

7-class FER (angry, disgusted, fear, happy, neutral, sad, surprised).  
MediaPipe landmarks + blendshapes + HOG, pixel CNN, and transfer learning.  
**Fixed epoch budget â€” no EarlyStopping / restore_best_weights.**

## Setup (Windows / Linux, Python 3.10â€“3.12)

```bash
python -m venv venv
# Windows: venv\Scripts\activate
source venv/bin/activate
pip install -r requirements.txt
```

CPU-only is fully supported (batch size and image size auto-adapt via `detect_device()`).

## Exact run order

### A) Smoke test (no real dataset needed)

```bash
python prepare_split.py --quick
python build_quick_features.py
python train.py --quick --models mlp,cnn --sets lm+bs+hog --epochs 4 --cnn-epochs 4
python search_depth.py --quick --model mlp --trials 4 --epochs 3
python train_transfer.py --quick --backbone mobilenetv2   # needs ImageNet weights download once
python compare_models.py
python -c "from common import assert_no_early_stopping; assert_no_early_stopping()"
```

### B) Full pipeline on FER2013-style data

```bash
# 1. Balanced split + dedup + histograms
python prepare_split.py --data ./fer2013 --train-per-class 800
# optional ablation: --merge-disgusted

# 2. Feature extraction (MediaPipe) on the original images
python extract.py --data ./fer2013
# (optional) top-up weak classes on TRAIN only
python augment_features.py --target-ratio 1.0

# 3. Train baselines
python train.py --models mlp,rf,cnn --sets lm,lm+bs,lm+hog,lm+bs+hog --epochs 40 --cnn-epochs 30

# 4. Depth search (CV on TRAIN only)
python search_depth.py --model mlp --trials 24 --epochs 15
python search_depth.py --model cnn --trials 12 --epochs 12 # Ù‡Ø°ÙŠ Ù…Ø²Ù„Øª Ù…Ø®Ø¯Ù…ØªÙ‡Ø§Ø´ 
python search_depth.py --model transfer --trials 3 --epochs 8 --backbone mobilenetv2

# 5. Transfer learning
python train_transfer.py --backbone mobilenetv2 --img-size 96 --epochs-head 10 --epochs-ft 10 --unfreeze 20
python train_transfer.py --backbone efficientnetb0 --img-size 96 --unfreeze 20

# 6. comparison + evaluation
python compare_models.py
python evaluate.py
python dataset_stats.py
```

## Key design choices

| Topic | Choice |
|---|---|
| Split | Dedup by average-hash **before** split. Val/test **balanced** per class. Train keeps **all** images (no undersampling). Minority classes (e.g. `disgusted`) are increased with classic augmentation on the **train** split only. |
| Metrics | Macro-F1 primary; also per-class P/R/F1, normalized confusion, top confused pairs. |
| Training | Fixed epochs. `ReduceLROnPlateau` or cosine schedule allowed. Class weights for imbalance + label smoothing 0.1 / focal loss optional. |
| Depth search | Optuna/grid + **3-fold stratified CV on train only**. Objective = mean val macro-F1. |
| Transfer | MobileNetV2 / EfficientNetB0 (GPU recommended). Two phases: frozen head then unfreeze last K. |
| Comparison | Evaluate each model on the same test set and compare (no 0.5/0.5 probability averaging). |

## Outputs in `results/`

- `01_raw_class_distribution.png`, `02_before_after_split.png`, `03_train_before_after_balancing.png`
- `04_depth_vs_f1.png`, `comparison_models.png`, `comparison_report.json`
- `all_results.csv`, `depth_search_*.csv`, `hist_*.json`, curves / diagnostics / confusion matrices
- `REPORT.md` â€” full write-up

## Files

| file | role |
|---|---|
| `prepare_split.py` | Task 1: analysis, dedup, balanced split |
| `build_quick_features.py` | Synthetic features for smoke tests |
| `extract.py` / `features.py` | MediaPipe â†’ lm / bs / hog |
| `train.py` | MLP / RF / CNN baselines |
| `search_depth.py` | Task 4: depth / width / unfreeze search |
| `train_transfer.py` | MobileNetV2 / EfficientNetB0 |
| `comparison.py` | Model comparison (no averaging) |
| `kmodels.py` | Builders + fixed-epoch `fit_keras` |
| `common.py` | Shared helpers, metrics, hashing, diagnostics |
| `prune.py` / `webcam.py` / `evaluate.py` | Original pruning + demo + report |


# emotion-fer2013

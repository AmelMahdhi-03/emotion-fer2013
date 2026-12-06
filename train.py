"""Step 2: train + compare MLP, Random Forest and CNN. Fixed number of epochs (NO early stopping).

    python train.py                                   # MLP + RF on 4 feature sets, plus the pixel CNN
    python train.py --models mlp,rf --sets lm+hog
    python train.py --models cnn --cnn-epochs 30
    python train.py --quick --models mlp,cnn --epochs 3 --cnn-epochs 3
Feature blocks: lm (landmarks+geometry), bs (blendshapes), hog (HOG on face crop).
Models: mlp (Keras, on features), rf (Random Forest, on features), cnn (Keras CNN on 48x48 pixels).
Outputs in results/: convergence curves, confusion matrices, per-class precision/recall/F1, comparison bar chart.
"""
import argparse
import json

import numpy as np

from common import (DATA_DIR, MODELS_DIR, RESULTS_DIR, SEED, Preprocessor, append_results,
                    compute_metrics, compute_metrics_full, ensure_dirs, file_mb, latency_ms,
                    load_features, save_comparison, save_confusion, save_curves, save_diagnostics,
                    save_history, save_per_class_bars, save_rf_curve, top_confused_pairs, CLASSES)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", default="lm,lm+bs,lm+hog,lm+bs+hog")
    ap.add_argument("--models", default="mlp,rf,cnn")
    ap.add_argument("--epochs", type=int, default=40, help="MLP epochs (fixed, no early stopping)")
    ap.add_argument("--cnn-epochs", type=int, default=30, help="CNN epochs (fixed, no early stopping)")
    ap.add_argument("--no-lr-schedule", action="store_true", help="constant learning rate")
    ap.add_argument("--rf-trees", type=int, default=300)
    ap.add_argument("--rf-depth", type=int, default=25)
    ap.add_argument("--aug", action="store_true", help="add data/features_aug.npz (train rows only)")
    ap.add_argument("--feature-version", choices=["v1", "v2"], default="v1")
    ap.add_argument("--skip-test", action="store_true", help="do not evaluate or report the test split")
    ap.add_argument("--no-best-json", action="store_true", help="do not write models/best_mlp.json")
    ap.add_argument("--suffix", default=None, help="name suffix for saved models (default: _aug with --aug)")
    ap.add_argument("--balance-power", type=float, default=0.5,
                    help="class weights = (balanced)^power ; 0 = none, 0.5 = soft (recommended when imbalanced), 1.0 = full balanced")
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--mlp-widths", default="512,256,128", help="comma-separated hidden widths")
    ap.add_argument("--label-smoothing", type=float, default=0.1)
    ap.add_argument("--loss", default="cce", choices=["cce", "focal"])
    ap.add_argument("--early-stopping", action="store_true", help="stop on val_loss (restore best weights)")
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--quick", action="store_true", help="short epochs / assume features.npz from build_quick_features")
    ap.add_argument("--cnn-blocks", type=int, default=3)
    args = ap.parse_args()
    if args.quick:
        args.epochs = min(args.epochs, 5)
        args.cnn_epochs = min(args.cnn_epochs, 5)
        args.rf_trees = min(args.rf_trees, 50)
    default_suffix = ("_v2_aug" if args.aug else "_v2") if args.feature_version == "v2" \
        else ("_aug" if args.aug else "")
    suffix = args.suffix if args.suffix is not None else default_suffix
    models = [m for m in args.models.split(",") if m]
    for m in models:
        if m not in ("mlp", "rf", "cnn"):
            raise SystemExit("unknown model '%s' (choose from mlp, rf, cnn)" % m)

    ensure_dirs()
    feature_path = DATA_DIR / ("features_v2.npz" if args.feature_version == "v2" else "features.npz")
    feats, y, split = load_features(feature_path, feature_version=args.feature_version)
    if args.aug:
        aug_path = DATA_DIR / ("features_aug_v2.npz" if args.feature_version == "v2"
                               else "features_aug.npz")
        a = np.load(aug_path, allow_pickle=False)
        if args.feature_version == "v2" and "feature_version" not in a.files:
            raise SystemExit("v2 augmented archive is missing feature_version metadata")
        if "feature_version" in a.files and str(a["feature_version"].item()) != args.feature_version:
            raise SystemExit("augmented archive feature version does not match --feature-version")
        for k in feats:
            feats[k] = np.concatenate([feats[k], a[k]])
        y = np.concatenate([y, a["y"]])
        split = np.concatenate([split, np.zeros(len(a["y"]), dtype=split.dtype)])
        print("added %d augmented training rows" % len(a["y"]))
    tr, va, te = split == 0, split == 1, split == 2
    if args.skip_test:
        print("train/val = %d/%d" % (tr.sum(), va.sum()))
    else:
        print("train/val/test = %d/%d/%d" % (tr.sum(), va.sum(), te.sum()))
    n_classes = int(y.max()) + 1
    class_names = CLASSES[:n_classes]
    bs_ok = float(feats["bs"].std()) > 0
    rows, best = [], None
    widths = tuple(int(w) for w in args.mlp_widths.split(",") if w)

    def log(tag, features, model_name, dim, pred_va, pred_te, lat, params, size, safe):
        val_metrics = compute_metrics_full(y[va], pred_va, class_names)
        val_acc = val_metrics["acc"]
        val_f1 = val_metrics["per_class"]["f1"]
        print("val_acc %.4f | val macro-F1 %.4f | val min-class F1 %.4f"
              % (val_acc, val_metrics["macro_f1"], min(val_f1)))
        print("val per-class F1:", dict(zip(class_names, val_f1)))
        if pred_te is None:
            m = None
            test_metrics = dict(test_acc=None, precision=None, recall=None, macro_f1=None)
        else:
            m = compute_metrics_full(y[te], pred_te, class_names)
            print("test acc %.4f | precision %.4f | recall %.4f | F1 %.4f | %.3f ms/sample | %.2f MB"
                  % (m["acc"], m["precision"], m["recall"], m["macro_f1"], lat, size))
            print("top confusions:", top_confused_pairs(m["cm"], class_names, 5))
            save_confusion(y[te], pred_te, RESULTS_DIR / ("cm_%s_%s.png" % (safe, model_name)), tag)
            save_per_class_bars(y[te], pred_te, RESULTS_DIR / ("perclass_%s_%s.png" % (safe, model_name)), tag)
            test_metrics = dict(test_acc=m["acc"], precision=m["precision"], recall=m["recall"], macro_f1=m["macro_f1"])
        rows.append(dict(experiment=tag, features=features, model=model_name, dim=dim, val_acc=val_acc,
                         val_macro_f1=val_metrics["macro_f1"], val_min_class_f1=min(val_f1),
                         val_per_class_f1=json.dumps(dict(zip(class_names, val_f1))),
                         **test_metrics, params=params, size_mb=round(size, 3),
                         latency_ms=None if lat is None else round(lat, 4)))
        return val_acc, m

    # ------------------------------------------------------------------ feature-based models
    for fs in args.sets.split(","):
        blocks = fs.split("+")
        if "bs" in blocks and not bs_ok:
            print("skip %s: blendshapes are all zeros" % fs)
            continue
        sub = {b: feats[b] for b in blocks}
        for model_name in [m for m in models if m in ("mlp", "rf")]:
            tag = "%s%s|%s" % (fs, suffix, model_name)
            safe = fs.replace("+", "_") + suffix
            print("\n=== %s ===" % tag)
            pre = Preprocessor(blocks, feature_version=args.feature_version).fit(
                {b: sub[b][tr] for b in blocks})
            masks = (("tr", tr), ("va", va)) if args.skip_test else (("tr", tr), ("va", va), ("te", te))
            X = {k: pre.transform({b: sub[b][m] for b in blocks}) for k, m in masks}
            pre.save(MODELS_DIR / ("%s_%s_pre.pkl" % (safe, model_name)))

            if model_name == "mlp":
                from kmodels import build_mlp, fit_keras, keras_to_numpy
                model = build_mlp(pre.dim, widths=widths, dropout=args.dropout, n_classes=n_classes)
                hist = fit_keras(model, X["tr"], y[tr], X["va"], y[va], epochs=args.epochs,
                                 cw_power=args.balance_power,
                                 lr_schedule=None if args.no_lr_schedule else "plateau",
                                 loss=args.loss, label_smoothing=args.label_smoothing,
                                 n_classes=n_classes,
                                 early_stopping=args.early_stopping, patience=args.patience)
                save_curves(hist, RESULTS_DIR / ("curves_%s_mlp.png" % safe), tag)
                save_diagnostics(hist, RESULTS_DIR / ("diag_%s_mlp.png" % safe), tag)
                save_history(hist, RESULTS_DIR / ("hist_%s_mlp.json" % safe))
                model.save(MODELS_DIR / ("%s_mlp.keras" % safe))
                nmlp = keras_to_numpy(model)
                npz = MODELS_DIR / ("%s_mlp.npz" % safe)
                nmlp.save(npz)
                check_x = X["va"] if args.skip_test else X["te"]
                check_x = check_x[:min(200, len(check_x))]
                kp = model.predict(check_x, verbose=0).argmax(1)
                assert (kp == nmlp.predict(check_x)).mean() > 0.99, "numpy export mismatch"
                pred_te = None if args.skip_test else nmlp.predict(X["te"])
                pred_va = nmlp.predict(X["va"])
                lat = None if args.skip_test else latency_ms(nmlp.predict, X["te"][:1])
                val_acc, _ = log(tag, fs + suffix, "mlp", pre.dim, pred_va, pred_te, lat, nmlp.n_params,
                                 file_mb(npz), safe)
                if best is None or val_acc > best["val_acc"]:
                    best = dict(set=fs, suffix=suffix, val_acc=val_acc)
            else:
                import joblib
                from sklearn.ensemble import RandomForestClassifier
                from sklearn.metrics import precision_recall_fscore_support
                rf = RandomForestClassifier(n_estimators=25, max_depth=args.rf_depth, min_samples_leaf=2,
                                            max_features="sqrt",
                                            n_jobs=-1, random_state=SEED, warm_start=True)
                curve = dict(trees=[], val_acc=[], val_precision=[], val_f1=[])
                for n in range(25, args.rf_trees + 1, 25):
                    rf.set_params(n_estimators=n)
                    rf.fit(X["tr"], y[tr])
                    pv = rf.predict(X["va"])
                    pr, _, f1, _ = precision_recall_fscore_support(y[va], pv, average="macro", zero_division=0)
                    curve["trees"].append(n)
                    curve["val_acc"].append(float((pv == y[va]).mean()))
                    curve["val_precision"].append(float(pr))
                    curve["val_f1"].append(float(f1))
                    print("  trees=%3d  val_acc=%.4f  precision=%.4f  F1=%.4f" % (n, curve["val_acc"][-1], pr, f1))
                save_rf_curve(curve, RESULTS_DIR / ("curves_%s_rf.png" % safe), "(%s)" % (fs + suffix))
                path = MODELS_DIR / ("%s_rf.joblib" % safe)
                joblib.dump(rf, path, compress=3)
                pred_te = None if args.skip_test else rf.predict(X["te"])
                pred_va = rf.predict(X["va"])
                rf.set_params(n_jobs=1)
                lat = None if args.skip_test else latency_ms(rf.predict, X["te"][:1], n=30, warmup=3, repeats=3)
                nodes = int(sum(t.tree_.node_count for t in rf.estimators_))
                log(tag, fs + suffix, "rf", pre.dim, pred_va, pred_te, lat, nodes, file_mb(path), safe)

    # ------------------------------------------------------------------ CNN on pixels
    if "cnn" in models:
        from kmodels import build_cnn, fit_keras
        tag, safe = "pixels%s|cnn" % suffix, "pixels%s" % suffix
        print("\n=== %s ===" % tag)
        Xp = (feats["pix"].astype(np.float32) / 255.0 - 0.5)[..., None]
        model = build_cnn(n_classes=n_classes, img_size=feats["pix"].shape[1], n_blocks=args.cnn_blocks)
        hist = fit_keras(model, Xp[tr], y[tr], Xp[va], y[va], epochs=args.cnn_epochs, batch=32,
                         cw_power=args.balance_power,
                         lr_schedule=None if args.no_lr_schedule else "plateau",
                         loss=args.loss, label_smoothing=args.label_smoothing,
                         n_classes=n_classes,
                         early_stopping=args.early_stopping, patience=args.patience)
        save_curves(hist, RESULTS_DIR / ("curves_%s_cnn.png" % safe), tag)
        save_diagnostics(hist, RESULTS_DIR / ("diag_%s_cnn.png" % safe), tag)
        save_history(hist, RESULTS_DIR / ("hist_%s_cnn.json" % safe))
        path = MODELS_DIR / ("%s_cnn.keras" % safe)
        model.save(path)
        pred_te = None if args.skip_test else model.predict(Xp[te], batch_size=64, verbose=0).argmax(1)
        pred_va = model.predict(Xp[va], batch_size=64, verbose=0).argmax(1)
        lat = None if args.skip_test else latency_ms(lambda a: model(a, training=False), Xp[te][:1], n=20, warmup=3, repeats=2)
        log(tag, "pixels" + suffix, "cnn", int(np.prod(feats["pix"].shape[1:])), pred_va, pred_te, lat,
            model.count_params(), file_mb(path), safe)

    df = append_results(rows)
    if rows and not args.skip_test:
        save_comparison(rows, RESULTS_DIR / "comparison.png")
    if best and not args.no_best_json:
        (MODELS_DIR / "best_mlp.json").write_text(json.dumps(best))
        print("\nBest MLP (by validation accuracy): %s%s" % (best["set"], suffix))
    if len(df) and not args.skip_test:
        print("\n" + df.to_string(index=False))


if __name__ == "__main__":
    main()


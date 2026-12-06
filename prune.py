"""Step 3: structured pruning of the best MLP (removes whole neurons -> really smaller & faster) + fine-tuning.

    python prune.py                       # uses models/best_mlp.json written by train.py
    python prune.py --set lm+bs --ratios 0.3,0.5,0.7,0.85
"""
import argparse

import numpy as np

from common import (MODELS_DIR, RESULTS_DIR, Preprocessor, append_results, blocks_to_numpy, compute_metrics,
                    ensure_dirs, file_mb, latency_ms, load_features, prune_blocks, resolve_run,
                    save_confusion, save_curves)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default=None, help="feature set, e.g. lm+bs (default: best from train.py)")
    ap.add_argument("--ratios", default="0.3,0.5,0.7")
    ap.add_argument("--finetune-epochs", type=int, default=25)
    ap.add_argument("--suffix", default=None, help="e.g. _aug (default: taken from best_mlp.json)")
    ap.add_argument("--balance-power", type=float, default=0.5)
    ap.add_argument("--dropout", type=float, default=0.3)
    args = ap.parse_args()

    from tensorflow import keras
    from kmodels import blocks_to_keras, fit_keras, keras_to_blocks

    ensure_dirs()
    fs, safe = resolve_run(args.set, args.suffix)
    run = safe.replace("_", "+", fs.count("+"))  # label used in the results table (e.g. lm+bs+hog_aug)
    blocks_names = fs.split("+")
    print("Pruning MLP:", safe)

    feats, y, split = load_features()
    tr, va, te = split == 0, split == 1, split == 2
    pre = Preprocessor.load(MODELS_DIR / ("%s_mlp_pre.pkl" % safe))
    X = {k: pre.transform({b: feats[b][m] for b in blocks_names}) for k, m in (("tr", tr), ("va", va), ("te", te))}

    # Inference/weight extraction only: compile=False avoids deserialising the
    # custom loss closure saved by kmodels.make_loss().
    base = keras.models.load_model(MODELS_DIR / ("%s_mlp.keras" % safe), compile=False)
    blocks, out = keras_to_blocks(base)

    def report(tag, nm, extra=None):
        pred = nm.predict(X["te"])
        m = compute_metrics(y[te], pred)
        npz = MODELS_DIR / ("%s_%s.npz" % (safe, tag))
        nm.save(npz)
        lat = latency_ms(nm.predict, X["te"][:1])
        widths = [W.shape[1] for W, _ in nm.layers]
        print("%-22s widths=%s params=%d acc=%.4f f1=%.4f size=%.3fMB lat=%.4fms"
              % (tag, widths, nm.n_params, m["acc"], m["macro_f1"], file_mb(npz), lat))
        row = dict(experiment="%s|mlp|%s" % (run, tag), features=run, model="mlp-" + tag, dim=pre.dim,
                   val_acc=float((nm.predict(X["va"]) == y[va]).mean()), test_acc=m["acc"],
                   precision=m["precision"], recall=m["recall"], macro_f1=m["macro_f1"],
                   params=nm.n_params, size_mb=round(file_mb(npz), 3),
                   latency_ms=round(lat, 4))
        return row, pred

    rows = []
    row, _ = report("dense", blocks_to_numpy(blocks, out))
    rows.append(row)

    for r in [float(v) for v in args.ratios.split(",")]:
        tag = "pruned%d" % round(r * 100)
        nb, no = prune_blocks(blocks, out, r)
        small = blocks_to_keras(pre.dim, nb, no, dropout=args.dropout)
        report(tag + "_nofinetune", blocks_to_numpy(nb, no))  # accuracy right after pruning (before recovery)
        hist = fit_keras(small, X["tr"], y[tr], X["va"], y[va], epochs=args.finetune_epochs, lr=3e-4,
                         verbose=2, cw_power=args.balance_power)   # fixed epochs, no early stopping
        save_curves(hist, RESULTS_DIR / ("curves_%s_%s.png" % (safe, tag)), "fine-tuning %s %s" % (run, tag))
        small.save(MODELS_DIR / ("%s_mlp_%s.keras" % (safe, tag)))
        nm = blocks_to_numpy(*keras_to_blocks(small))
        row, pred = report(tag, nm)
        rows.append(row)
        save_confusion(y[te], pred, RESULTS_DIR / ("cm_%s_%s.png" % (safe, tag)), "%s %s" % (fs, tag))

    df = append_results(rows)
    print("\n" + df.to_string(index=False))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = df[df.features == run]
    d = d[d.model.str.startswith("mlp-") & ~d.model.str.contains("nofinetune")]
    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.plot(d.params, d.test_acc, "o-")
    for _, r in d.iterrows():
        ax.annotate(r.model.replace("mlp-", ""), (r.params, r.test_acc), fontsize=8)
    ax.set_xscale("log")
    ax.set_xlabel("parameters")
    ax.set_ylabel("test accuracy")
    ax.set_title("pruning: accuracy vs size (%s)" % run)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "pruning_curve.png", dpi=120)


if __name__ == "__main__":
    main()

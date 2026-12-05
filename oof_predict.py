"""Write per-row malignant probabilities for a 5-fold run, out-of-fold or on the test set.

--split oof: every training row is scored by the one fold model that did not train on it,
using the same patient-grouped split as ResNet.py / EfficientNet.py
(StratifiedGroupKFold(5, shuffle=True, random_state=42) on labels, grouped by patient_id).
--split test: every test row is scored by the average of the five fold models, exactly as
evaluate.py measures an ensemble.

Output CSV columns: row,patient_id,side,view,kind,abnormality_id,image_uid,label,fold,prob.
Default output: eval_results/oof/<run dir without 'checkpoints_'>_<split>.csv. Existing
outputs are skipped unless --force is given.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader, Subset

from DataSetAugmentation import MammogramRawDataset, TransformDataset, get_val_transforms
from evaluate import _collect_probs_and_labels, load_model

CSV_TYPES = {"oof": ["mass_train", "calc_train"], "test": ["mass_test", "calc_test"]}


def checkpoint_path(model_name, run_dir, fold):
    name = f"fold{fold}_best.pth" if model_name in ("resnet", "convnext") else f"best_model_fold_{fold}.pth"
    return Path(run_dir) / name


def row_metadata(csv_types, raw):
    """Re-read the CSVs exactly as MammogramRawDataset does and check they line up."""
    frames = []
    for csv_type in csv_types:
        df = pd.read_csv(raw._get_csv_path(csv_type)).dropna(subset=["pathology"])
        frames.append(pd.DataFrame({
            "patient_id": df["patient_id"].values,
            "side": df["left or right breast"].values,
            "view": df["image view"].values,
            "kind": csv_type.split("_")[0],
            "abnormality_id": df["abnormality id"].values,
            "image_uid": df["image file path"].str.strip().str.split("/").str[2].values,
            "label": [0 if "benign" in p.strip().lower() else 1 for p in df["pathology"]],
        }))
    meta = pd.concat(frames, ignore_index=True)
    labels = [lbl for _, lbl in raw.samples]
    if len(meta) != len(labels) or meta["label"].tolist() != labels:
        raise RuntimeError(f"CSV rows ({len(meta)}) do not line up with dataset samples ({len(labels)})")
    if meta["patient_id"].tolist() != list(raw.patient_ids):
        raise RuntimeError("CSV patient ids do not line up with dataset patient ids")
    meta.insert(0, "row", np.arange(len(meta)))
    return meta, labels


def make_loader(dataset):
    return DataLoader(dataset, batch_size=8, shuffle=False, num_workers=4,
                      pin_memory=torch.cuda.is_available())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, choices=["resnet", "efficientnet", "convnext"])
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--image-hw", type=int, nargs=2, required=True, metavar=("H", "W"))
    parser.add_argument("--amp", action="store_true", help="bfloat16; use for runs trained with --amp.")
    parser.add_argument("--tta", action="store_true")
    parser.add_argument("--split", required=True, choices=["oof", "test"])
    parser.add_argument("--out", default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    out = Path(args.out) if args.out else (
        Path("eval_results/oof") / f"{run_dir.name.removeprefix('checkpoints_')}_{args.split}.csv")
    if out.exists() and not args.force:
        print(f"{out} exists; skipping (use --force to overwrite)")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raw = MammogramRawDataset(CSV_TYPES[args.split])
    meta, labels = row_metadata(CSV_TYPES[args.split], raw)
    ds = TransformDataset(raw, get_val_transforms(tuple(args.image_hw)))
    probs = np.full(len(meta), np.nan)

    if args.split == "oof":
        meta["fold"] = 0
        skf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
        for k, (_, val_idx) in enumerate(skf.split(np.zeros(len(labels)), labels, groups=raw.patient_ids), 1):
            model = load_model(args.model, checkpoint_path(args.model, run_dir, k), device)
            p, y = _collect_probs_and_labels([model], make_loader(Subset(ds, val_idx)), device, args.tta, args.amp)
            assert (y == np.array(labels)[val_idx]).all()
            probs[val_idx] = p
            meta.loc[val_idx, "fold"] = k
            fold_auc = roc_auc_score(y, p)
            print(f"fold {k}: n={len(val_idx)} auc={fold_auc:.4f} f1@0.5={f1_score(y, p > 0.5):.4f}", flush=True)
            del model
            torch.cuda.empty_cache()
    else:
        meta["fold"] = ""
        models = [load_model(args.model, checkpoint_path(args.model, run_dir, k), device) for k in range(1, 6)]
        p, y = _collect_probs_and_labels(models, make_loader(ds), device, args.tta, args.amp)
        assert (y == np.array(labels)).all()
        probs[:] = p

    assert not np.isnan(probs).any()
    meta["prob"] = probs
    y, preds = meta["label"].values, probs > 0.5
    print(f"[{args.model} {args.split}] n={len(y)} auc={roc_auc_score(y, probs):.4f} "
          f"acc={accuracy_score(y, preds):.4f} prec={precision_score(y, preds, zero_division=0):.4f} "
          f"rec={recall_score(y, preds, zero_division=0):.4f} f1={f1_score(y, preds, zero_division=0):.4f}")
    out.parent.mkdir(parents=True, exist_ok=True)
    meta.to_csv(out, index=False)
    print(f"wrote {out} ({len(meta)} rows)")


if __name__ == "__main__":
    main()

"""Compare a base model with an equal-weight average of models, from oof_predict.py probability files.

    py -m bcd.evaluation.compare_oof --split oof --base R_oof.csv --blend R_oof.csv C_oof.csv

Prints, for the base, each blend member and the blend: ROC-AUC, hard-benign AUC (MALIGNANT rows
against BENIGN rows, the benign lesions that needed a callback), and F1, precision and recall at
threshold 0.5; plus the Pearson correlation of every pair of input files. With --split oof it
prints ADOPT if the blend raises AUC by at least 0.005 over the base and does not lower the
hard-benign AUC, otherwise REJECT. With --split test it prints no verdict.
"""
import argparse
from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

CSVS = {"oof": ["data/raw/csv/mass_case_description_train_set.csv", "data/raw/csv/calc_case_description_train_set.csv"],
        "test": ["data/raw/csv/mass_case_description_test_set.csv", "data/raw/csv/calc_case_description_test_set.csv"]}
ROWS = {"oof": 2864, "test": 704}


def pathology(split):
    """Pathology per row, in MammogramRawDataset / oof_predict.py order (mass, then calcification)."""
    return np.concatenate([pd.read_csv(f).dropna(subset=["pathology"])["pathology"].str.strip().values
                           for f in CSVS[split]])


def metrics(label, prob, hard):
    pred = prob > 0.5
    return {"auc": roc_auc_score(label, prob), "hard": roc_auc_score(label[hard], prob[hard]),
            "f1": f1_score(label, pred), "prec": precision_score(label, pred), "rec": recall_score(label, pred)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", required=True, choices=["oof", "test"])
    parser.add_argument("--base", required=True)
    parser.add_argument("--blend", required=True, nargs="+")
    args = parser.parse_args()

    paths = list(dict.fromkeys([args.base] + args.blend))
    frames = {p: pd.read_csv(p) for p in paths}
    first = frames[paths[0]]
    for p, df in frames.items():
        if len(df) != ROWS[args.split]:
            raise RuntimeError(f"{p}: {len(df)} rows, expected {ROWS[args.split]} for --split {args.split}")
        if not (df["row"].equals(first["row"]) and df["label"].equals(first["label"])):
            raise RuntimeError(f"{p}: row or label column differs from {paths[0]}")
    path_arr = pathology(args.split)
    if len(path_arr) != ROWS[args.split]:
        raise RuntimeError(f"CSV pathology rows {len(path_arr)} != {ROWS[args.split]}")
    label = first["label"].values
    hard = np.isin(path_arr, ["MALIGNANT", "BENIGN"])

    def show(name, m):
        print(f"{name:<6} auc={m['auc']:.4f} hard_benign_auc={m['hard']:.4f} "
              f"f1@0.5={m['f1']:.4f} prec={m['prec']:.4f} rec={m['rec']:.4f}")

    base = metrics(label, frames[args.base]["prob"].values, hard)
    show("BASE", base)
    print(f"       {args.base}")
    for p in args.blend:
        show("MEMBER", metrics(label, frames[p]["prob"].values, hard))
        print(f"       {p}")
    blend = metrics(label, np.mean([frames[p]["prob"].values for p in args.blend], axis=0), hard)
    show("BLEND", blend)
    for a, b in combinations(paths, 2):
        r = np.corrcoef(frames[a]["prob"].values, frames[b]["prob"].values)[0, 1]
        print(f"corr={r:.3f}  {a}  vs  {b}")

    d_auc, d_hard = blend["auc"] - base["auc"], blend["hard"] - base["hard"]
    print(f"delta auc={d_auc:+.4f} hard_benign_auc={d_hard:+.4f} f1@0.5={blend['f1'] - base['f1']:+.4f}")
    if args.split == "oof":
        print("ADOPT" if d_auc >= 0.005 and d_hard >= 0 else "REJECT")
    else:
        print("held-out check; does not change the decision")


if __name__ == "__main__":
    main()

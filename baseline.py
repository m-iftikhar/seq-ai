"""Baseline: k-mer frequencies + logistic regression (a classic bioinformatics method).

Usage:
    python baseline.py --data data/human_nontata_promoters
"""
import argparse
import json

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from data import kmer_features, load_dataset


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--k", type=int, default=4)
    args = p.parse_args()

    tr_s, tr_y, te_s, te_y, classes = load_dataset(args.data)
    Xtr, Xte = kmer_features(tr_s, args.k), kmer_features(te_s, args.k)
    clf = LogisticRegression(max_iter=2000, C=10).fit(Xtr * 100, tr_y)
    prob = clf.predict_proba(Xte * 100)
    pred = prob.argmax(1)

    res = {"model": f"{args.k}-mer + logistic regression",
           "accuracy": round(accuracy_score(te_y, pred) * 100, 2),
           "macro_f1": round(f1_score(te_y, pred, average="macro") * 100, 2)}
    if len(classes) == 2:
        res["auc"] = round(roc_auc_score(te_y, prob[:, 1]) * 100, 2)
    print(res)
    with open("results_baseline.json", "w") as f:
        json.dump(res, f, indent=2)
    return res


if __name__ == "__main__":
    main()

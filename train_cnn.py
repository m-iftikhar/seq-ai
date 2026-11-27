"""Train the attention CNN and compare with the k-mer baseline.

Usage:
    python train_cnn.py --data data/human_nontata_promoters --epochs 15
"""
import argparse
import json

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

from data import load_dataset, one_hot
from model import SeqCNN


def predict(model, loader, device):
    model.eval()
    probs = []
    with torch.no_grad():
        for x, m, _ in loader:
            logits, _ = model(x.to(device), m.to(device))
            probs.append(logits.softmax(1).cpu())
    return torch.cat(probs).numpy()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tr_s, tr_y, te_s, te_y, classes = load_dataset(args.data)
    # hold out 10% of training data as a validation set for choosing the best epoch
    idx = np.random.default_rng(0).permutation(len(tr_s))
    cut = int(0.9 * len(idx))
    va_s, va_y = [tr_s[i] for i in idx[cut:]], tr_y[idx[cut:]]
    tr_s, tr_y = [tr_s[i] for i in idx[:cut]], tr_y[idx[:cut]]
    max_len = int(min(np.percentile([len(s) for s in tr_s], 95), 1000))
    print(f"{len(classes)} classes {classes} | train {len(tr_s)} | test {len(te_s)} | max_len {max_len}")

    def loader(seqs, y, shuffle):
        X, M = one_hot(seqs, max_len)
        ds = TensorDataset(torch.from_numpy(X), torch.from_numpy(M), torch.from_numpy(y).long())
        return DataLoader(ds, args.batch, shuffle=shuffle)

    train_loader, val_loader = loader(tr_s, tr_y, True), loader(va_s, va_y, False)
    test_loader = loader(te_s, te_y, False)
    model = SeqCNN(len(classes)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()

    best_acc, best_state = 0.0, None
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for x, m, y in train_loader:
            x, m, y = x.to(device), m.to(device), y.to(device)
            logits, _ = model(x, m)
            loss = loss_fn(logits, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(y)
        acc = accuracy_score(va_y, predict(model, val_loader, device).argmax(1))
        print(f"Epoch {epoch:2d} | loss {total / len(tr_y):.4f} | val acc {acc * 100:.2f}%")
        if acc > best_acc:
            best_acc, best_state = acc, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    prob = predict(model, test_loader, device)
    pred = prob.argmax(1)
    res = {"model": "CNN + attention pooling",
           "accuracy": round(accuracy_score(te_y, pred) * 100, 2),
           "macro_f1": round(f1_score(te_y, pred, average="macro") * 100, 2)}
    if len(classes) == 2:
        res["auc"] = round(roc_auc_score(te_y, prob[:, 1]) * 100, 2)
    print(res)
    with open("results_cnn.json", "w") as f:
        json.dump(res, f, indent=2)
    torch.save({"classes": classes, "max_len": max_len, "state_dict": model.cpu().state_dict()}, "seq_model.pth")
    print("Saved seq_model.pth and results_cnn.json (best epoch chosen on validation set)")


if __name__ == "__main__":
    main()

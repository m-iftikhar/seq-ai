"""Loading DNA/RNA sequence datasets and turning sequences into numbers."""
import csv
import itertools
import os

import numpy as np

BASES = "ACGT"
INDEX = {b: i for i, b in enumerate(BASES)}


def clean(seq):
    return seq.strip().upper().replace("U", "T")  # RNA -> DNA alphabet


def read_folder_dataset(root, split):
    """Folder layout (used by Genomic Benchmarks): root/<split>/<class_name>/*.txt
    Each file holds one sequence."""
    split_dir = os.path.join(root, split)
    classes = sorted(d for d in os.listdir(split_dir) if os.path.isdir(os.path.join(split_dir, d)))
    seqs, labels = [], []
    for ci, c in enumerate(classes):
        folder = os.path.join(split_dir, c)
        for name in sorted(os.listdir(folder)):
            with open(os.path.join(folder, name)) as f:
                seqs.append(clean(f.read()))
            labels.append(ci)
    return seqs, np.array(labels), classes


def read_csv_dataset(path):
    """CSV with columns: sequence,label  (use this for your own data, e.g. RNALocate)."""
    with open(path) as f:
        rows = list(csv.DictReader(f))
    classes = sorted({r["label"] for r in rows})
    seqs = [clean(r["sequence"]) for r in rows]
    labels = np.array([classes.index(r["label"]) for r in rows])
    return seqs, labels, classes


def load_dataset(path):
    """Returns (train_seqs, train_y, test_seqs, test_y, classes)."""
    if path.endswith(".csv"):
        seqs, y, classes = read_csv_dataset(path)
        idx = np.random.default_rng(0).permutation(len(seqs))
        cut = int(0.8 * len(idx))
        tr, te = idx[:cut], idx[cut:]
        return [seqs[i] for i in tr], y[tr], [seqs[i] for i in te], y[te], classes
    tr_s, tr_y, classes = read_folder_dataset(path, "train")
    te_s, te_y, _ = read_folder_dataset(path, "test")
    return tr_s, tr_y, te_s, te_y, classes


def parse_fasta(text):
    """Parse FASTA text (or plain sequences, one per line). Returns [(name, seq)]."""
    lines = [l.strip() for l in text.strip().splitlines() if l.strip()]
    if not lines:
        return []
    if not lines[0].startswith(">"):
        return [(f"seq{i + 1}", clean(l)) for i, l in enumerate(lines)]
    records, name, parts = [], None, []
    for line in lines:
        if line.startswith(">"):
            if name is not None:
                records.append((name, clean("".join(parts))))
            name, parts = line[1:].strip() or f"seq{len(records) + 1}", []
        else:
            parts.append(line)
    if name is not None:
        records.append((name, clean("".join(parts))))
    return records


def kmer_features(seqs, k=4):
    """Normalized k-mer frequency vector for each sequence (4**k features)."""
    vocab = {"".join(p): i for i, p in enumerate(itertools.product(BASES, repeat=k))}
    X = np.zeros((len(seqs), len(vocab)), dtype=np.float32)
    for n, s in enumerate(seqs):
        for i in range(len(s) - k + 1):
            j = vocab.get(s[i:i + k])
            if j is not None:
                X[n, j] += 1
        total = X[n].sum()
        if total:
            X[n] /= total
    return X


def one_hot(seqs, max_len):
    """Returns (X: N x 4 x max_len float32, mask: N x max_len bool). Unknown bases (N) are all zeros."""
    X = np.zeros((len(seqs), 4, max_len), dtype=np.float32)
    mask = np.zeros((len(seqs), max_len), dtype=bool)
    for n, s in enumerate(seqs):
        s = s[:max_len]
        mask[n, :len(s)] = True
        for i, b in enumerate(s):
            j = INDEX.get(b)
            if j is not None:
                X[n, j, i] = 1.0
    return X, mask

"""CNN with attention pooling for DNA/RNA sequence classification.

The attention weights tell us which positions in the sequence the model used,
so each prediction comes with an explanation.
"""
import torch
import torch.nn as nn


class SeqCNN(nn.Module):
    def __init__(self, n_classes, channels=128, kernel=9, dropout=0.2):
        super().__init__()
        pad = kernel // 2
        self.conv = nn.Sequential(
            nn.Conv1d(4, channels, kernel, padding=pad), nn.BatchNorm1d(channels), nn.ReLU(), nn.Dropout(dropout),
            nn.Conv1d(channels, channels, kernel, padding=pad), nn.BatchNorm1d(channels), nn.ReLU(), nn.Dropout(dropout),
        )
        self.attention = nn.Conv1d(channels, 1, 1)
        self.fc = nn.Linear(channels, n_classes)

    def forward(self, x, mask):
        """x: (B, 4, L) one-hot, mask: (B, L) True for real bases.
        Returns logits (B, n_classes) and attention weights (B, L)."""
        h = self.conv(x)
        scores = self.attention(h).squeeze(1).masked_fill(~mask, -1e9)
        att = scores.softmax(dim=-1)
        pooled = (h * att.unsqueeze(1)).sum(dim=-1)
        return self.fc(pooled), att

"""Web server: paste FASTA sequences, get predictions and an attention map per sequence.

Backend: FastAPI (REST API). Frontend: static/index.html (plain HTML + JavaScript).

Usage:
    python server.py        then open http://localhost:8000
API:
    POST /api/predict   {"fasta": ">s1\\nACGT..."}
"""
import os

import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from data import one_hot, parse_fasta
from model import SeqCNN

MAX_SEQS = 50

ckpt = torch.load("seq_model.pth", map_location="cpu")
CLASSES, MAX_LEN = ckpt["classes"], ckpt["max_len"]
model = SeqCNN(len(CLASSES))
model.load_state_dict(ckpt["state_dict"])
model.eval()

app = FastAPI(title="Sequence AI")
STATIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")


class Query(BaseModel):
    fasta: str


@app.get("/")
def home():
    return FileResponse(os.path.join(STATIC, "index.html"))


@app.get("/api/info")
def info():
    return {"classes": CLASSES, "max_len": MAX_LEN}


@app.post("/api/predict")
def predict(q: Query):
    records = parse_fasta(q.fasta)
    if not records:
        raise HTTPException(400, "No sequences found.")
    if len(records) > MAX_SEQS:
        raise HTTPException(400, f"Please send at most {MAX_SEQS} sequences.")
    bad = [n for n, s in records if not s or set(s) - set("ACGTN")]
    if bad:
        raise HTTPException(400, f"Invalid characters in: {', '.join(bad[:5])}. Use A, C, G, T/U, N.")

    seqs = [s for _, s in records]
    X, M = one_hot(seqs, MAX_LEN)
    with torch.no_grad():
        logits, att = model(torch.from_numpy(X), torch.from_numpy(M))
    probs = logits.softmax(1).numpy()
    att = att.numpy()

    results = []
    for i, (name, seq) in enumerate(records):
        n = min(len(seq), MAX_LEN)
        a = att[i, :n]
        a = (a / a.max()).round(3).tolist() if a.max() > 0 else a.tolist()
        results.append({
            "name": name,
            "sequence": seq[:n],
            "truncated": len(seq) > MAX_LEN,
            "prediction": CLASSES[int(probs[i].argmax())],
            "probabilities": {c: round(float(p), 4) for c, p in zip(CLASSES, probs[i])},
            "attention": a,
        })
    return {"results": results}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)

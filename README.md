# Sequence AI: Explainable DNA/RNA Sequence Classification with a Web Server

A learning project on **AI for bioinformatics**. It classifies DNA/RNA sequences (for example: is this sequence a promoter?), shows **which positions** the model used for its decision, and serves the model through a **web server** so anyone can use it in the browser.

```
FASTA → one-hot encoding → CNN → attention pooling → class + attention map
                                                  ↘ FastAPI REST API → web page
```

## What it includes

| File | What it does |
|---|---|
| `download_data.py` | Downloads a [Genomic Benchmarks](https://github.com/ML-Bioinfo-CEITEC/genomic_benchmarks) dataset (default: human non-TATA promoters) |
| `baseline.py` | Classic method: 4-mer frequencies + logistic regression |
| `model.py` | CNN with **attention pooling**; the attention weights explain each prediction |
| `train_cnn.py` | Trains the CNN (best epoch picked on a validation split), reports accuracy, F1, AUC |
| `server.py` | **FastAPI** backend: `POST /api/predict` with FASTA, input checks, limits |
| `static/index.html` | Frontend: paste sequences, see probabilities and a colored attention map |

Your own data also works: a CSV with `sequence,label` columns (for example, RNA subcellular localization data from RNALocate).

## Results (human_nontata_promoters)

| Model | Accuracy | Macro F1 | AUC |
|---|---|---|---|
| 4-mer + logistic regression | _fill_ | _fill_ | _fill_ |
| CNN + attention | _fill_ | _fill_ | _fill_ |

_Add a screenshot of the web server here._

## How to run

```bash
pip install -r requirements.txt
python download_data.py
python baseline.py --data data/human_nontata_promoters
python train_cnn.py --data data/human_nontata_promoters --epochs 15
python server.py      # open http://localhost:8000
```

Training takes a few minutes on a free Google Colab GPU.

## Next steps

- Replace one-hot encoding with embeddings from a pre-trained DNA/RNA language model
- Multi-label prediction (a sequence can be in more than one location)
- Check if high-attention regions match known motifs (e.g. compare with JASPAR)

## Author

Muhammad Iftikhar — muhammadiftikhar.dev@gmail.com

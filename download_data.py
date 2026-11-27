"""Download a dataset from Genomic Benchmarks (Gresova et al., BMC Genomic Data 2023).

Default: human_nontata_promoters (is this DNA sequence a promoter or not?).
Other options: demo_human_or_worm, human_enhancers_cohn, human_ocr_ensembl

Usage:
    pip install genomic-benchmarks
    python download_data.py --name human_nontata_promoters
"""
import argparse
import os

from genomic_benchmarks.loc2seq import download_dataset

p = argparse.ArgumentParser()
p.add_argument("--name", default="human_nontata_promoters")
args = p.parse_args()

path = download_dataset(args.name, version=0, dest_path=os.path.abspath("data"))
print("Dataset saved to:", path)

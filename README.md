# Semantic Plagiarism Engine

A command-line plagiarism detection engine that compares text using **MinHash + LSH** and **TF-IDF weighted SimHash**. It supports pairwise comparison, corpus-wide near-duplicate search, and evaluation on labeled question pairs.

## Features

- **Pairwise comparison** — Jaccard similarity, MinHash estimation, and SimHash similarity between two texts or files
- **Corpus search** — LSH-based candidate retrieval over a folder of `.txt` documents
- **Labeled evaluation** — Accuracy, precision, recall, and F1 on duplicate/non-duplicate pairs
- **Multilingual preprocessing** — English and Persian stopword removal and normalization

## Requirements

- Python 3.9+
- See `requirements.txt` for dependencies

## Dataset (required for evaluation)

This repository does **not** include the evaluation dataset. To run the `pairs` command, download the **Quora Question Pairs** dataset from Kaggle:

https://www.kaggle.com/datasets/quora/question-pairs-dataset

After downloading, place the CSV file (typically `train.csv`) in:

```
data/raw/
```

Example:

```
data/raw/train.csv
```

You need a Kaggle account to download the dataset. The `compare` and `corpus` commands do not require this dataset.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

## Usage

### Compare two texts

```bash
plagiarism-engine compare \
  --text-a "What is machine learning?" \
  --text-b "What is ML?"
```

Or compare two files:

```bash
plagiarism-engine compare --file-a path/to/a.txt --file-b path/to/b.txt
```

### Search a text corpus

Place `.txt` files in a directory, then run:

```bash
plagiarism-engine corpus --corpus path/to/corpus --output outputs/candidates.csv
```

### Evaluate on labeled pairs

```bash
plagiarism-engine pairs \
  --pairs data/raw/train.csv \
  --limit 1000 \
  --output outputs/metrics.csv
```

Common options:

| Flag | Default | Description |
|------|---------|-------------|
| `--shingle-size` | `3` | Word shingle size for MinHash |
| `--num-perm` | `128` | Number of MinHash permutations |
| `--threshold-minhash` | `0.5` | Duplicate threshold for MinHash |
| `--threshold-simhash` | `0.75` | Duplicate threshold for SimHash |
| `--limit` | none | Max rows to evaluate (`pairs` only) |

Evaluation writes `outputs/metrics.csv` and `outputs/error_analysis_samples.json`.

## Project structure

```
semantic-plagiarism-engine/
├── src/plagiarism_engine/   # Core library and CLI
│   ├── cli.py               # Command-line interface
│   ├── preprocessing.py     # Tokenization and shingles
│   ├── minhash.py           # MinHash signatures
│   ├── lsh.py                 # LSH index
│   ├── simhash.py             # TF-IDF weighted SimHash
│   ├── dataset.py             # Data loading helpers
│   └── evaluation.py          # Classification metrics
├── data/raw/                # Place downloaded Kaggle CSV here
├── outputs/                 # Generated results (gitignored contents)
├── pyproject.toml
└── requirements.txt
```

## License

Add your license here before publishing.

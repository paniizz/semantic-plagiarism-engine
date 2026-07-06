from pathlib import Path
from typing import Dict, Optional, Union

import pandas as pd


def read_text_file(path: Union[str, Path]) -> str:
    path = Path(path)
    return path.read_text(encoding="utf-8", errors="ignore")


def load_text_corpus(corpus_dir: Union[str, Path]) -> Dict[str, str]:
    corpus_dir = Path(corpus_dir)

    if not corpus_dir.exists():
        raise FileNotFoundError(f"Corpus directory not found: {corpus_dir}")

    docs = {}
    for path in sorted(corpus_dir.glob("*.txt")):
        docs[path.name] = read_text_file(path)

    return docs


def load_quora_pairs(
    csv_path: Union[str, Path],
    text_col_a: str = "question1",
    text_col_b: str = "question2",
    label_col: str = "is_duplicate",
    limit: Optional[int] = None,
) -> pd.DataFrame:
    csv_path = Path(csv_path)

    if not csv_path.exists():
        raise FileNotFoundError(f"Pairs CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)

    required_cols = [text_col_a, text_col_b, label_col]
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(
                f"Column '{col}' not found in CSV. Available columns: {list(df.columns)}"
            )

    df = df[required_cols].dropna()
    df[label_col] = df[label_col].astype(int)

    if limit is not None:
        df = df.head(limit)

    return df.reset_index(drop=True)

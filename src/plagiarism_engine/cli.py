import argparse
import json
import time
from pathlib import Path
from typing import Optional

import pandas as pd

from plagiarism_engine.preprocessing import (
    tokenize,
    word_shingles,
    jaccard_similarity,
)
from plagiarism_engine.minhash import MinHasher
from plagiarism_engine.lsh import LSHIndex
from plagiarism_engine.simhash import SimHasher
from plagiarism_engine.dataset import (
    read_text_file,
    load_text_corpus,
    load_quora_pairs,
)
from plagiarism_engine.evaluation import evaluate_binary


def get_input_text(text_value: Optional[str], file_value: Optional[str]) -> str:
    if text_value is not None:
        return text_value
    if file_value is not None:
        return read_text_file(file_value)
    raise ValueError("Either text or file input must be provided.")


def compare_items(args):
    text_a = get_input_text(args.text_a, args.file_a)
    text_b = get_input_text(args.text_b, args.file_b)

    print("\n=== Input Preview ===")
    print(f"A: {text_a[:200]}")
    print(f"B: {text_b[:200]}")

    shingles_a = word_shingles(text_a, k=args.shingle_size)
    shingles_b = word_shingles(text_b, k=args.shingle_size)

    exact_jaccard = jaccard_similarity(shingles_a, shingles_b)

    mh = MinHasher(num_perm=args.num_perm, seed=42)
    sig_a = mh.signature(shingles_a)
    sig_b = mh.signature(shingles_b)
    estimated_jaccard = mh.estimate_jaccard_from_signatures(sig_a, sig_b)

    tokens_a = tokenize(text_a)
    tokens_b = tokenize(text_b)

    sh = SimHasher(n_bits=64)
    idf = sh.build_idf([tokens_a, tokens_b])

    fp_a = sh.fingerprint(tokens_a, idf=idf)
    fp_b = sh.fingerprint(tokens_b, idf=idf)

    hamming = sh.hamming_distance(fp_a, fp_b)
    simhash_similarity = sh.similarity_from_hamming(fp_a, fp_b)

    print("\n=== Similarity Results ===")
    print(f"Exact Jaccard Similarity:       {exact_jaccard:.4f}")
    print(f"MinHash Estimated Jaccard:      {estimated_jaccard:.4f}")
    print(f"SimHash Hamming Distance:       {hamming}")
    print(f"SimHash Similarity:             {simhash_similarity:.4f}")

    minhash_pred = int(estimated_jaccard >= args.threshold_minhash)
    simhash_pred = int(simhash_similarity >= args.threshold_simhash)

    print("\n=== Prediction ===")
    print(f"MinHash duplicate?              {bool(minhash_pred)}")
    print(f"SimHash duplicate?              {bool(simhash_pred)}")


def search_corpus(args):
    docs = load_text_corpus(args.corpus)

    if not docs:
        print(f"No .txt files found in corpus directory: {args.corpus}")
        return

    print(f"Loaded {len(docs)} documents.")

    mh = MinHasher(num_perm=args.num_perm, seed=42)
    lsh = LSHIndex(num_perm=args.num_perm, bands=args.bands)

    doc_shingles = {}
    doc_signatures = {}

    print("Building MinHash signatures and LSH index...")

    for doc_id, text in docs.items():
        shingles = word_shingles(text, k=args.shingle_size)
        signature = mh.signature(shingles)

        doc_shingles[doc_id] = shingles
        doc_signatures[doc_id] = signature
        lsh.add(doc_id, signature)

    candidate_pairs = sorted(lsh.candidate_pairs())

    print(f"Found {len(candidate_pairs)} candidate pairs from LSH.")

    rows = []

    for doc_a, doc_b in candidate_pairs:
        sig_a = doc_signatures[doc_a]
        sig_b = doc_signatures[doc_b]

        est_jaccard = mh.estimate_jaccard_from_signatures(sig_a, sig_b)
        exact_jaccard = jaccard_similarity(doc_shingles[doc_a], doc_shingles[doc_b])

        if est_jaccard >= args.threshold_minhash or exact_jaccard >= args.threshold_jaccard:
            rows.append({
                "doc_a": doc_a,
                "doc_b": doc_b,
                "estimated_jaccard": round(est_jaccard, 4),
                "exact_jaccard": round(exact_jaccard, 4),
            })

    result_df = pd.DataFrame(rows)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if result_df.empty:
        print("No suspicious document pairs found.")
        result_df = pd.DataFrame(columns=["doc_a", "doc_b", "estimated_jaccard", "exact_jaccard"])

    result_df.to_csv(output_path, index=False)

    print("\n=== Corpus Search Results ===")
    print(result_df.to_string(index=False))
    print(f"\nSaved candidate results to: {output_path}")


def eval_pairs(args):
    print(f"Loading dataset from: {args.pairs}")

    df = load_quora_pairs(
        csv_path=args.pairs,
        text_col_a=args.text_col_a,
        text_col_b=args.text_col_b,
        label_col=args.label_col,
        limit=args.limit,
    )

    print(f"Loaded {len(df)} labeled pairs.")

    y_true = []
    y_pred_minhash = []
    y_pred_simhash = []
    errors = []

    mh = MinHasher(num_perm=args.num_perm, seed=42)
    sh = SimHasher(n_bits=64)

    all_docs_tokens = []
    for _, row in df.iterrows():
        tokens_a = tokenize(str(row[args.text_col_a]))
        tokens_b = tokenize(str(row[args.text_col_b]))
        all_docs_tokens.append(tokens_a)
        all_docs_tokens.append(tokens_b)

    idf = sh.build_idf(all_docs_tokens)

    time_minhash_start = time.time()
    minhash_scores = []

    for _, row in df.iterrows():
        text_a = str(row[args.text_col_a])
        text_b = str(row[args.text_col_b])
        label = int(row[args.label_col])

        shingles_a = word_shingles(text_a, k=args.shingle_size)
        shingles_b = word_shingles(text_b, k=args.shingle_size)

        sig_a = mh.signature(shingles_a)
        sig_b = mh.signature(shingles_b)

        score = mh.estimate_jaccard_from_signatures(sig_a, sig_b)
        pred = 1 if score >= args.threshold_minhash else 0

        y_true.append(label)
        y_pred_minhash.append(pred)
        minhash_scores.append(score)

    minhash_total_time = time.time() - time_minhash_start

    time_simhash_start = time.time()
    simhash_scores = []

    for _, row in df.iterrows():
        text_a = str(row[args.text_col_a])
        text_b = str(row[args.text_col_b])

        tokens_a = tokenize(text_a)
        tokens_b = tokenize(text_b)

        fp_a = sh.fingerprint(tokens_a, idf=idf)
        fp_b = sh.fingerprint(tokens_b, idf=idf)

        score = sh.similarity_from_hamming(fp_a, fp_b)
        pred = 1 if score >= args.threshold_simhash else 0

        y_pred_simhash.append(pred)
        simhash_scores.append(score)

    simhash_total_time = time.time() - time_simhash_start

    metrics_minhash = evaluate_binary(y_true, y_pred_minhash)
    metrics_simhash = evaluate_binary(y_true, y_pred_simhash)

    metrics_rows = [
        {
            "method": "MinHash",
            "threshold": args.threshold_minhash,
            "accuracy": metrics_minhash["accuracy"],
            "precision": metrics_minhash["precision"],
            "recall": metrics_minhash["recall"],
            "f1": metrics_minhash["f1"],
            "tp": metrics_minhash["tp"],
            "tn": metrics_minhash["tn"],
            "fp": metrics_minhash["fp"],
            "fn": metrics_minhash["fn"],
            "total": metrics_minhash["total"],
            "total_time_sec": round(minhash_total_time, 4),
            "avg_time_per_pair_ms": round((minhash_total_time / len(df)) * 1000, 4) if len(df) else 0.0,
        },
        {
            "method": "SimHash",
            "threshold": args.threshold_simhash,
            "accuracy": metrics_simhash["accuracy"],
            "precision": metrics_simhash["precision"],
            "recall": metrics_simhash["recall"],
            "f1": metrics_simhash["f1"],
            "tp": metrics_simhash["tp"],
            "tn": metrics_simhash["tn"],
            "fp": metrics_simhash["fp"],
            "fn": metrics_simhash["fn"],
            "total": metrics_simhash["total"],
            "total_time_sec": round(simhash_total_time, 4),
            "avg_time_per_pair_ms": round((simhash_total_time / len(df)) * 1000, 4) if len(df) else 0.0,
        },
    ]

    for i, row in df.iterrows():
        if len(errors) >= args.max_errors:
            break

        true_label = int(row[args.label_col])
        mh_pred = y_pred_minhash[i]
        sh_pred = y_pred_simhash[i]

        if mh_pred != true_label or sh_pred != true_label:
            errors.append({
                "index": i,
                "text_a": str(row[args.text_col_a]),
                "text_b": str(row[args.text_col_b]),
                "true_label": true_label,
                "minhash_score": round(minhash_scores[i], 4),
                "minhash_pred": mh_pred,
                "simhash_score": round(simhash_scores[i], 4),
                "simhash_pred": sh_pred,
            })

    metrics_df = pd.DataFrame(metrics_rows)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_df.to_csv(output_path, index=False)

    error_path = output_path.parent / "error_analysis_samples.json"
    with open(error_path, "w", encoding="utf-8") as f:
        json.dump(errors, f, ensure_ascii=False, indent=2)

    print("\n=== Evaluation Results ===")
    print(metrics_df.to_string(index=False))
    print(f"\nSaved metrics to: {output_path}")
    print(f"Saved error analysis samples to: {error_path}")


def build_parser():
    parser = argparse.ArgumentParser(
        prog="plagiarism_engine",
        description="CLI plagiarism detection engine using MinHash+LSH and SimHash",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    compare_parser = subparsers.add_parser("compare", help="Compare two texts or two files")

    group_a = compare_parser.add_mutually_exclusive_group(required=True)
    group_a.add_argument("--text-a", type=str, help="Direct text input A")
    group_a.add_argument("--file-a", type=str, help="Path to file A")

    group_b = compare_parser.add_mutually_exclusive_group(required=True)
    group_b.add_argument("--text-b", type=str, help="Direct text input B")
    group_b.add_argument("--file-b", type=str, help="Path to file B")

    compare_parser.add_argument("--shingle-size", type=int, default=3)
    compare_parser.add_argument("--num-perm", type=int, default=128)
    compare_parser.add_argument("--threshold-minhash", type=float, default=0.5)
    compare_parser.add_argument("--threshold-simhash", type=float, default=0.75)
    compare_parser.set_defaults(func=compare_items)

    corpus_parser = subparsers.add_parser("corpus", help="Find suspicious document pairs in a corpus folder")
    corpus_parser.add_argument("--corpus", type=str, required=True, help="Path to corpus directory")
    corpus_parser.add_argument("--shingle-size", type=int, default=3)
    corpus_parser.add_argument("--num-perm", type=int, default=128)
    corpus_parser.add_argument("--bands", type=int, default=32)
    corpus_parser.add_argument("--threshold-minhash", type=float, default=0.5)
    corpus_parser.add_argument("--threshold-jaccard", type=float, default=0.3)
    corpus_parser.add_argument("--output", type=str, default="outputs/candidates.csv")
    corpus_parser.set_defaults(func=search_corpus)

    pairs_parser = subparsers.add_parser("pairs", help="Evaluate on labeled text pairs CSV")
    pairs_parser.add_argument("--pairs", type=str, required=True, help="Path to pairs CSV")
    pairs_parser.add_argument("--text-col-a", type=str, default="question1")
    pairs_parser.add_argument("--text-col-b", type=str, default="question2")
    pairs_parser.add_argument("--label-col", type=str, default="is_duplicate")
    pairs_parser.add_argument("--limit", type=int, default=None)
    pairs_parser.add_argument("--shingle-size", type=int, default=3)
    pairs_parser.add_argument("--num-perm", type=int, default=128)
    pairs_parser.add_argument("--threshold-minhash", type=float, default=0.5)
    pairs_parser.add_argument("--threshold-simhash", type=float, default=0.75)
    pairs_parser.add_argument("--max-errors", type=int, default=20)
    pairs_parser.add_argument("--output", type=str, default="outputs/metrics.csv")
    pairs_parser.set_defaults(func=eval_pairs)

    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

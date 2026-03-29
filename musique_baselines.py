#!/usr/bin/env python3
"""
MuSiQue 2-Hop Baselines

Three baselines on 2-hop questions only (id.startswith("2hop")):
  1. RoBERTa-base fine-tuned on ALL paragraphs concatenated (oracle context)
  2. BM25 Retriever + same RoBERTa QA model (reuses fine-tuned weights)
  3. Gold Supporting Facts + same RoBERTa QA model (single pass, no decomp)

Usage:
  python download_musique.py                         # get dataset
  python musique_baselines.py                        # full run
  python musique_baselines.py --max_train_samples 500 --max_dev_samples 200 --num_epochs 1
  python musique_baselines.py --skip_training        # reuse saved model
"""

import json
import os
import string
import re
import collections
import argparse
import random
import numpy as np
from typing import List, Dict

import torch
from torch.utils.data import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForQuestionAnswering,
    TrainingArguments,
    Trainer,
    default_data_collator,
)
from rank_bm25 import BM25Okapi

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
MODEL_NAME = "roberta-base"
MAX_SEQ_LENGTH = 512
DOC_STRIDE = 128
MAX_ANSWER_LENGTH = 30
BM25_TOP_N = 5
MODEL_SAVE_PATH = "roberta_musique_qa"


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_musique_2hop(file_path: str) -> List[Dict]:
    """Load MuSiQue JSONL, keeping only 2-hop examples."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(
            f"Dataset file not found: {file_path}\n"
            "Run: python download_musique.py"
        )
    data = []
    with open(file_path, encoding="utf-8") as f:
        for line in f:
            item = json.loads(line.strip())
            if item["id"].startswith("2hop"):
                data.append(item)
    print(f"Loaded {len(data)} 2-hop examples from {file_path}")
    return data


def get_context_all_paragraphs(item: Dict) -> str:
    """Concatenate ALL paragraphs as context (Baseline 1 — oracle)."""
    return " ".join(p["paragraph_text"] for p in item["paragraphs"])


def get_context_supporting(item: Dict) -> str:
    """Use only gold supporting paragraphs (Baseline 3)."""
    texts = [p["paragraph_text"] for p in item["paragraphs"] if p.get("is_supporting", False)]
    return " ".join(texts) if texts else get_context_all_paragraphs(item)


def get_context_bm25(item: Dict, top_n: int = BM25_TOP_N) -> str:
    """BM25-retrieve top-n paragraphs (Baseline 2)."""
    paragraphs = item["paragraphs"]
    if len(paragraphs) <= top_n:
        return get_context_all_paragraphs(item)
    corpus = [p["paragraph_text"].lower().split() for p in paragraphs]
    bm25 = BM25Okapi(corpus)
    query_tokens = item["question"].lower().split()
    scores = bm25.get_scores(query_tokens)
    top_indices = sorted(np.argsort(scores)[::-1][:top_n].tolist())
    return " ".join(paragraphs[i]["paragraph_text"] for i in top_indices)


# ---------------------------------------------------------------------------
# SQuAD-style evaluation metrics
# ---------------------------------------------------------------------------

def normalize_answer(s: str) -> str:
    def remove_articles(text):
        return re.sub(r"\b(a|an|the)\b", " ", text)
    def white_space_fix(text):
        return " ".join(text.split())
    def remove_punc(text):
        return "".join(ch for ch in text if ch not in set(string.punctuation))
    return white_space_fix(remove_articles(remove_punc(s.lower())))


def get_tokens(s: str) -> List[str]:
    return normalize_answer(s).split() if s else []


def compute_exact(gold: str, pred: str) -> int:
    return int(normalize_answer(gold) == normalize_answer(pred))


def compute_f1(gold: str, pred: str) -> float:
    gold_toks = get_tokens(gold)
    pred_toks = get_tokens(pred)
    if not gold_toks or not pred_toks:
        return float(gold_toks == pred_toks)
    common = collections.Counter(gold_toks) & collections.Counter(pred_toks)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_toks)
    recall = num_same / len(gold_toks)
    return (2 * precision * recall) / (precision + recall)


def evaluate_predictions(examples: List[Dict], predictions: List[str]) -> Dict:
    em_list, f1_list = [], []
    for item, pred in zip(examples, predictions):
        gold = item["answer"]
        em_list.append(compute_exact(gold, pred))
        f1_list.append(compute_f1(gold, pred))
    return {
        "exact_match": float(np.mean(em_list) * 100),
        "f1": float(np.mean(f1_list) * 100),
        "num_examples": len(examples),
    }


# ---------------------------------------------------------------------------
# QA training dataset
# ---------------------------------------------------------------------------

class QADataset(Dataset):
    def __init__(self, encodings: Dict):
        keep = ["input_ids", "attention_mask", "start_positions", "end_positions"]
        self.data = {k: v for k, v in encodings.items() if k in keep}

    def __len__(self):
        return len(self.data["input_ids"])

    def __getitem__(self, idx):
        return {k: torch.tensor(v[idx]) for k, v in self.data.items()}


def _find_answer_char_span(answer: str, context: str):
    """Case-insensitive search; returns (start_char, end_char) or (None, None)."""
    idx = context.lower().find(answer.lower())
    if idx == -1:
        return None, None
    return idx, idx + len(answer)


def prepare_train_features(
    items: List[Dict],
    tokenizer,
    context_fn,
    max_length: int = MAX_SEQ_LENGTH,
    doc_stride: int = DOC_STRIDE,
):
    """
    Tokenize QA examples with sliding-window stride.
    Returns a dict with start_positions and end_positions added.
    """
    questions = [item["question"].strip() for item in items]
    contexts = [context_fn(item) for item in items]
    answers = [item["answer"] for item in items]

    tokenized = tokenizer(
        questions,
        contexts,
        max_length=max_length,
        truncation="only_second",
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
        stride=doc_stride,
        padding="max_length",
    )

    sample_mapping = tokenized.pop("overflow_to_sample_mapping")
    offset_mapping = tokenized.pop("offset_mapping")

    start_positions, end_positions = [], []

    for i, offsets in enumerate(offset_mapping):
        input_ids = tokenized["input_ids"][i]
        cls_index = input_ids.index(tokenizer.cls_token_id)
        sequence_ids = tokenized.sequence_ids(i)

        sample_idx = sample_mapping[i]
        answer_text = answers[sample_idx]
        context = contexts[sample_idx]

        ans_start, ans_end = _find_answer_char_span(answer_text, context)

        if ans_start is None:
            start_positions.append(cls_index)
            end_positions.append(cls_index)
            continue

        # Find first and last context token indices in this window
        tok_s = 0
        while tok_s < len(sequence_ids) and sequence_ids[tok_s] != 1:
            tok_s += 1
        tok_e = len(input_ids) - 1
        while tok_e >= 0 and sequence_ids[tok_e] != 1:
            tok_e -= 1

        # If answer is not fully in this window, label as CLS (will be ignored)
        if not (offsets[tok_s][0] <= ans_start and offsets[tok_e][1] >= ans_end):
            start_positions.append(cls_index)
            end_positions.append(cls_index)
            continue

        # Advance tok_s until we pass the answer start character
        s = tok_s
        while s <= tok_e and offsets[s][0] <= ans_start:
            s += 1
        start_pos = s - 1

        # Retreat tok_e until we pass the answer end character
        e = tok_e
        while e >= tok_s and offsets[e][1] >= ans_end:
            e -= 1
        end_pos = e + 1

        start_positions.append(start_pos)
        end_positions.append(end_pos)

    tokenized["start_positions"] = start_positions
    tokenized["end_positions"] = end_positions
    return tokenized


# ---------------------------------------------------------------------------
# Model training
# ---------------------------------------------------------------------------

def train_qa_model(
    train_data: List[Dict],
    tokenizer,
    args,
) -> AutoModelForQuestionAnswering:
    """Fine-tune RoBERTa-base on all-paragraphs context (trains Baseline 1 weights)."""
    print(f"\nFine-tuning {MODEL_NAME} on {len(train_data)} 2-hop training examples...")
    print("Building training features (tokenizing with stride)...")

    features = prepare_train_features(
        train_data, tokenizer, get_context_all_paragraphs
    )
    train_dataset = QADataset(features)
    print(f"  -> {len(train_dataset)} windows after stride tokenization")

    model = AutoModelForQuestionAnswering.from_pretrained(MODEL_NAME)

    use_cuda = torch.cuda.is_available()
    training_args = TrainingArguments(
        output_dir=MODEL_SAVE_PATH,
        num_train_epochs=args.num_epochs,
        per_device_train_batch_size=args.batch_size,
        learning_rate=3e-5,
        warmup_ratio=0.1,
        weight_decay=0.01,
        logging_steps=100,
        save_strategy="no",
        use_cpu=not use_cuda,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        fp16=use_cuda,
        report_to="none",
        dataloader_num_workers=0,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=default_data_collator,
    )
    trainer.train()

    model.save_pretrained(MODEL_SAVE_PATH)
    tokenizer.save_pretrained(MODEL_SAVE_PATH)
    print(f"Model saved to {MODEL_SAVE_PATH}/")
    return model


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------

def _find_best_span(start_logits: np.ndarray, end_logits: np.ndarray):
    """
    Vectorized O(n^2) best-span search using numpy broadcasting.
    For n=512 this is a 512x512 matrix (~2 MB) — fast and manageable.
    Constraints: start <= end, end - start < MAX_ANSWER_LENGTH.
    """
    n = len(start_logits)
    score_matrix = start_logits[:, None] + end_logits[None, :]   # (n, n)
    i_idx = np.arange(n)[:, None]
    j_idx = np.arange(n)[None, :]
    invalid = (j_idx < i_idx) | ((j_idx - i_idx) >= MAX_ANSWER_LENGTH)
    score_matrix[invalid] = -1e9
    best = int(np.argmax(score_matrix))
    return best // n, best % n   # (start_tok, end_tok)


def predict_answer(
    question: str,
    context: str,
    model: AutoModelForQuestionAnswering,
    tokenizer,
    device: torch.device,
) -> str:
    """
    Sliding-window extractive QA inference.
    All context windows are evaluated; the globally best span is returned.
    """
    if not context.strip():
        return ""

    inputs = tokenizer(
        question,
        context,
        max_length=MAX_SEQ_LENGTH,
        truncation="only_second",
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
        stride=DOC_STRIDE,
        padding="max_length",
        return_tensors="pt",
    )

    n_chunks = inputs["input_ids"].shape[0]
    offset_mapping_all = inputs.pop("offset_mapping")   # (n_chunks, seq_len, 2)

    best_score = -1e18
    best_start_char = 0
    best_end_char = 0

    for chunk_i in range(n_chunks):
        chunk_input = {
            "input_ids": inputs["input_ids"][chunk_i : chunk_i + 1].to(device),
            "attention_mask": inputs["attention_mask"][chunk_i : chunk_i + 1].to(device),
        }
        with torch.no_grad():
            outputs = model(**chunk_input)

        start_logits = outputs.start_logits[0].cpu().numpy().astype(float)
        end_logits = outputs.end_logits[0].cpu().numpy().astype(float)
        offsets = offset_mapping_all[chunk_i].tolist()
        sequence_ids = inputs.sequence_ids(chunk_i)

        # Mask out question tokens and padding
        ctx_mask = np.array([1.0 if s == 1 else 0.0 for s in sequence_ids])
        start_logits = np.where(ctx_mask, start_logits, -1e9)
        end_logits = np.where(ctx_mask, end_logits, -1e9)

        start_tok, end_tok = _find_best_span(start_logits, end_logits)
        score = float(start_logits[start_tok]) + float(end_logits[end_tok])

        if score > best_score:
            best_score = score
            best_start_char = offsets[start_tok][0]
            best_end_char = offsets[end_tok][1]

    return context[best_start_char:best_end_char]


def predict_all(
    items: List[Dict],
    context_fn,
    model: AutoModelForQuestionAnswering,
    tokenizer,
    device: torch.device,
    label: str = "Predicting",
) -> List[str]:
    predictions = []
    n = len(items)
    for i, item in enumerate(items):
        if i % 200 == 0:
            print(f"  [{label}] {i}/{n}")
        ctx = context_fn(item)
        pred = predict_answer(item["question"], ctx, model, tokenizer, device)
        predictions.append(pred)
    print(f"  [{label}] {n}/{n} done")
    return predictions


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="MuSiQue 2-hop baselines")
    parser.add_argument(
        "--train_file", default="musique_ans_v1.0_train.jsonl",
        help="Path to MuSiQue training JSONL"
    )
    parser.add_argument(
        "--dev_file", default="musique_ans_v1.0_dev.jsonl",
        help="Path to MuSiQue validation JSONL"
    )
    parser.add_argument(
        "--num_epochs", type=int, default=3,
        help="Training epochs (default: 3)"
    )
    parser.add_argument(
        "--batch_size", type=int, default=4,
        help="Per-device batch size (default: 4; use with --gradient_accumulation_steps 4 for effective batch 16)"
    )
    parser.add_argument(
        "--max_train_samples", type=int, default=None,
        help="Cap training examples — useful for CPU debugging"
    )
    parser.add_argument(
        "--max_dev_samples", type=int, default=None,
        help="Cap dev examples — useful for quick eval"
    )
    parser.add_argument(
        "--gradient_accumulation_steps", type=int, default=4,
        help="Gradient accumulation steps (default: 4; effective batch = batch_size * grad_accum)"
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for train sampling (default: 42)"
    )
    parser.add_argument(
        "--bm25_top_n", type=int, default=BM25_TOP_N,
        help=f"BM25 paragraphs to retrieve (default: {BM25_TOP_N})"
    )
    parser.add_argument(
        "--skip_training", action="store_true",
        help="Load model from MODEL_SAVE_PATH instead of training"
    )
    parser.add_argument(
        "--results_file", default="results.json",
        help="Output file for all results (default: results.json)"
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_gpu = torch.cuda.is_available()
    print("=" * 64)
    if use_gpu:
        gpu_name = torch.cuda.get_device_name(0)
        print(f"  Training device : GPU  ({gpu_name})")
    else:
        print("  Training device : CPU  (no CUDA GPU detected)")
    print(f"  Effective batch : {args.batch_size} x {args.gradient_accumulation_steps} = {args.batch_size * args.gradient_accumulation_steps}")
    print(f"  Epochs          : {args.num_epochs}   LR: 3e-5   Seed: {args.seed}")
    print("=" * 64)

    # ---- Load data
    print("\n--- Loading dataset ---")
    train_data = load_musique_2hop(args.train_file)
    dev_data = load_musique_2hop(args.dev_file)
    if args.max_train_samples and args.max_train_samples < len(train_data):
        random.seed(args.seed)
        train_data = random.sample(train_data, args.max_train_samples)
        print(f"  Randomly sampled {len(train_data)} training examples (seed={args.seed})")
    if args.max_dev_samples and args.max_dev_samples < len(dev_data):
        random.seed(args.seed)
        dev_data = dev_data[: args.max_dev_samples]
        print(f"  (capped dev at {len(dev_data)} examples)")

    # ---- Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    # ---- Train (Baseline 1) or load saved model
    if args.skip_training and os.path.exists(MODEL_SAVE_PATH):
        print(f"\n--- Loading fine-tuned model from {MODEL_SAVE_PATH}/ ---")
        model = AutoModelForQuestionAnswering.from_pretrained(MODEL_SAVE_PATH)
        tokenizer = AutoTokenizer.from_pretrained(MODEL_SAVE_PATH)
    else:
        print("\n--- Baseline 1: Fine-tuning RoBERTa on all paragraphs ---")
        model = train_qa_model(train_data, tokenizer, args)

    model.to(device)
    model.eval()

    # ---- Evaluate Baseline 1: All paragraphs (oracle context)
    print("\n--- Baseline 1: RoBERTa + All Paragraphs (oracle context) ---")
    preds_b1 = predict_all(
        dev_data, get_context_all_paragraphs, model, tokenizer, device,
        label="B1-AllParagraphs",
    )
    results_b1 = evaluate_predictions(dev_data, preds_b1)
    print(f"  EM: {results_b1['exact_match']:.2f}  F1: {results_b1['f1']:.2f}")

    # ---- Evaluate Baseline 2: BM25 retrieval
    print(f"\n--- Baseline 2: BM25 (top-{args.bm25_top_n}) + RoBERTa ---")
    bm25_fn = lambda item: get_context_bm25(item, args.bm25_top_n)
    preds_b2 = predict_all(
        dev_data, bm25_fn, model, tokenizer, device,
        label="B2-BM25",
    )
    results_b2 = evaluate_predictions(dev_data, preds_b2)
    print(f"  EM: {results_b2['exact_match']:.2f}  F1: {results_b2['f1']:.2f}")

    # ---- Evaluate Baseline 3: Gold supporting facts
    print("\n--- Baseline 3: Gold Supporting Facts + RoBERTa ---")
    preds_b3 = predict_all(
        dev_data, get_context_supporting, model, tokenizer, device,
        label="B3-SupportingFacts",
    )
    results_b3 = evaluate_predictions(dev_data, preds_b3)
    print(f"  EM: {results_b3['exact_match']:.2f}  F1: {results_b3['f1']:.2f}")

    # ---- Save results
    all_results = {
        "baseline_1_roberta_all_paragraphs": results_b1,
        "baseline_2_bm25_roberta": {**results_b2, "bm25_top_n": args.bm25_top_n},
        "baseline_3_supporting_facts_roberta": results_b3,
        "config": {
            "model": MODEL_NAME,
            "num_epochs": args.num_epochs,
            "batch_size": args.batch_size,
            "train_samples_used": len(train_data),
            "max_train_samples": args.max_train_samples,
            "max_dev_samples": args.max_dev_samples,
            "seed": args.seed,
            "gradient_accumulation_steps": args.gradient_accumulation_steps,
            "bm25_top_n": args.bm25_top_n,
            "device": str(device),
        },
    }
    with open(args.results_file, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved to {args.results_file}")

    # ---- Comparison table
    col_w = 46
    print("\n" + "=" * 64)
    print("FINAL RESULTS  --  MuSiQue 2-hop validation set")
    print("=" * 64)
    print(f"  {'Baseline':<{col_w}}  {'EM':>7}  {'F1':>7}")
    print("  " + "-" * 62)
    rows = [
        ("1. RoBERTa + All Paragraphs (oracle context)", results_b1),
        (f"2. BM25 (top-{args.bm25_top_n}) + RoBERTa", results_b2),
        ("3. Gold Supporting Facts + RoBERTa", results_b3),
    ]
    for name, res in rows:
        print(f"  {name:<{col_w}}  {res['exact_match']:>6.2f}%  {res['f1']:>6.2f}%")
    print("=" * 64)
    print(f"  (n = {len(dev_data)} 2-hop dev examples)")


if __name__ == "__main__":
    main()

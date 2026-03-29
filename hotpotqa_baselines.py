#!/usr/bin/env python3
"""
HotpotQA Baselines — same three baselines as MuSiQue for direct comparison.

Dataset: hotpot_qa (distractor setting) from HuggingFace.
  Each example has 10 paragraphs: 2 gold + 8 adversarial distractors.
  Yes/No answer questions are excluded (not extractable as spans).

Three baselines (all reuse the same fine-tuned RoBERTa-base weights):
  1. RoBERTa-base fine-tuned on ALL 10 paragraphs concatenated (oracle context)
  2. BM25 Retriever (top-N) + same RoBERTa QA model
  3. Gold Supporting Paragraphs + same RoBERTa QA model (single pass, no decomp)

Usage (Colab):
  !python hotpotqa_baselines.py
  !python hotpotqa_baselines.py --max_train_samples 500 --num_epochs 3 --batch_size 16 --seed 42
  !python hotpotqa_baselines.py --skip_training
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
MODEL_SAVE_PATH = "roberta_hotpotqa"
SKIP_YN = True          # exclude yes/no answers (not extractable as spans)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def _para_text(sentences: List[str]) -> str:
    """Join a list of sentences into one paragraph string."""
    return " ".join(s.strip() for s in sentences)


def load_hotpotqa(split: str, skip_yn: bool = SKIP_YN) -> List[Dict]:
    """
    Load HotpotQA (distractor) from HuggingFace.
    Normalises context into a flat list of dicts so the rest of the code
    is dataset-agnostic.
    """
    from datasets import load_dataset
    print(f"Loading HotpotQA ({split}) from HuggingFace...")
    raw = load_dataset("hotpot_qa", "distractor", trust_remote_code=False)[split]

    data = []
    skipped_yn = 0
    for item in raw:
        ans = item["answer"]
        if skip_yn and ans.lower() in ("yes", "no"):
            skipped_yn += 1
            continue

        # Build paragraph list compatible with our context functions
        paragraphs = []
        for title, sents in zip(item["context"]["title"],
                                item["context"]["sentences"]):
            paragraphs.append({
                "title": title,
                "paragraph_text": _para_text(sents),
            })

        # Mark supporting paragraphs (by title)
        sup_titles = set(item["supporting_facts"]["title"])
        for p in paragraphs:
            p["is_supporting"] = p["title"] in sup_titles

        data.append({
            "id": item["id"],
            "question": item["question"],
            "answer": ans,
            "type": item["type"],
            "paragraphs": paragraphs,
        })

    yn_msg = f", skipped {skipped_yn} yes/no" if skip_yn else ""
    print(f"  {split}: {len(data)} extractable examples{yn_msg}")
    return data


# ---------------------------------------------------------------------------
# Context helpers (identical interface to musique_baselines.py)
# ---------------------------------------------------------------------------

def get_context_all_paragraphs(item: Dict) -> str:
    """Concatenate ALL 10 paragraphs (oracle context, Baseline 1)."""
    return " ".join(p["paragraph_text"] for p in item["paragraphs"])


def get_context_supporting(item: Dict) -> str:
    """Use only gold supporting paragraphs (Baseline 3)."""
    texts = [p["paragraph_text"] for p in item["paragraphs"]
             if p.get("is_supporting", False)]
    return " ".join(texts) if texts else get_context_all_paragraphs(item)


def get_context_bm25(item: Dict, top_n: int = BM25_TOP_N) -> str:
    """BM25-retrieve top-n paragraphs (Baseline 2)."""
    paragraphs = item["paragraphs"]
    if len(paragraphs) <= top_n:
        return get_context_all_paragraphs(item)
    corpus = [p["paragraph_text"].lower().split() for p in paragraphs]
    bm25 = BM25Okapi(corpus)
    scores = bm25.get_scores(item["question"].lower().split())
    top_idx = sorted(np.argsort(scores)[::-1][:top_n].tolist())
    return " ".join(paragraphs[i]["paragraph_text"] for i in top_idx)


# ---------------------------------------------------------------------------
# SQuAD-style evaluation metrics (identical to musique_baselines.py)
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
# QA training dataset + tokenization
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
    questions = [item["question"].strip() for item in items]
    contexts  = [context_fn(item) for item in items]
    answers   = [item["answer"] for item in items]

    tokenized = tokenizer(
        questions, contexts,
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
        input_ids   = tokenized["input_ids"][i]
        cls_index   = input_ids.index(tokenizer.cls_token_id)
        sequence_ids = tokenized.sequence_ids(i)
        sample_idx  = sample_mapping[i]

        ans_start, ans_end = _find_answer_char_span(answers[sample_idx],
                                                    contexts[sample_idx])
        if ans_start is None:
            start_positions.append(cls_index)
            end_positions.append(cls_index)
            continue

        tok_s = 0
        while tok_s < len(sequence_ids) and sequence_ids[tok_s] != 1:
            tok_s += 1
        tok_e = len(input_ids) - 1
        while tok_e >= 0 and sequence_ids[tok_e] != 1:
            tok_e -= 1

        if not (offsets[tok_s][0] <= ans_start and offsets[tok_e][1] >= ans_end):
            start_positions.append(cls_index)
            end_positions.append(cls_index)
            continue

        s = tok_s
        while s <= tok_e and offsets[s][0] <= ans_start:
            s += 1
        e = tok_e
        while e >= tok_s and offsets[e][1] >= ans_end:
            e -= 1

        start_positions.append(s - 1)
        end_positions.append(e + 1)

    tokenized["start_positions"] = start_positions
    tokenized["end_positions"]   = end_positions
    return tokenized


# ---------------------------------------------------------------------------
# Model training
# ---------------------------------------------------------------------------

def train_qa_model(train_data, tokenizer, args):
    """Fine-tune RoBERTa-base on all-paragraphs context (shared weights for all 3 baselines)."""
    print(f"\nFine-tuning {MODEL_NAME} on {len(train_data)} HotpotQA training examples...")
    print("Tokenizing with stride...")

    features = prepare_train_features(train_data, tokenizer, get_context_all_paragraphs)
    train_dataset = QADataset(features)
    print(f"  -> {len(train_dataset)} windows after stride tokenization")

    model = AutoModelForQuestionAnswering.from_pretrained(MODEL_NAME)
    use_cuda = torch.cuda.is_available()

    training_args = TrainingArguments(
        output_dir=MODEL_SAVE_PATH,
        num_train_epochs=args.num_epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=3e-5,
        warmup_ratio=0.1,
        weight_decay=0.01,
        logging_steps=100,
        save_strategy="no",
        use_cpu=not use_cuda,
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
# Prediction (sliding-window, identical logic to musique_baselines.py)
# ---------------------------------------------------------------------------

def _find_best_span(start_logits: np.ndarray, end_logits: np.ndarray):
    n = len(start_logits)
    score_matrix = start_logits[:, None] + end_logits[None, :]
    i_idx = np.arange(n)[:, None]
    j_idx = np.arange(n)[None, :]
    invalid = (j_idx < i_idx) | ((j_idx - i_idx) >= MAX_ANSWER_LENGTH)
    score_matrix[invalid] = -1e9
    best = int(np.argmax(score_matrix))
    return best // n, best % n


def predict_answer(question, context, model, tokenizer, device):
    if not context.strip():
        return ""
    inputs = tokenizer(
        question, context,
        max_length=MAX_SEQ_LENGTH,
        truncation="only_second",
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
        stride=DOC_STRIDE,
        padding="max_length",
        return_tensors="pt",
    )
    n_chunks = inputs["input_ids"].shape[0]
    offset_mapping_all = inputs.pop("offset_mapping")
    best_score = -1e18
    best_start_char = best_end_char = 0

    for ci in range(n_chunks):
        chunk = {
            "input_ids":      inputs["input_ids"][ci:ci+1].to(device),
            "attention_mask": inputs["attention_mask"][ci:ci+1].to(device),
        }
        with torch.no_grad():
            out = model(**chunk)
        sl = out.start_logits[0].cpu().numpy().astype(float)
        el = out.end_logits[0].cpu().numpy().astype(float)
        offsets = offset_mapping_all[ci].tolist()
        seq_ids = inputs.sequence_ids(ci)
        mask = np.array([1.0 if s == 1 else 0.0 for s in seq_ids])
        sl = np.where(mask, sl, -1e9)
        el = np.where(mask, el, -1e9)
        st, et = _find_best_span(sl, el)
        score = float(sl[st]) + float(el[et])
        if score > best_score:
            best_score = score
            best_start_char = offsets[st][0]
            best_end_char   = offsets[et][1]

    return context[best_start_char:best_end_char]


def predict_all(items, context_fn, model, tokenizer, device, label="Predicting"):
    predictions = []
    n = len(items)
    for i, item in enumerate(items):
        if i % 200 == 0:
            print(f"  [{label}] {i}/{n}")
        predictions.append(predict_answer(item["question"], context_fn(item),
                                          model, tokenizer, device))
    print(f"  [{label}] {n}/{n} done")
    return predictions


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="HotpotQA 3-baseline extractive QA")
    parser.add_argument("--num_epochs",   type=int,   default=3)
    parser.add_argument("--batch_size",   type=int,   default=16,
                        help="Per-device batch size")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument("--max_train_samples", type=int, default=None,
                        help="Randomly sample N training examples (seed-controlled)")
    parser.add_argument("--max_dev_samples",   type=int, default=None,
                        help="Cap dev set (default: use all ~7000)")
    parser.add_argument("--bm25_top_n",   type=int,   default=BM25_TOP_N)
    parser.add_argument("--seed",         type=int,   default=42)
    parser.add_argument("--skip_training", action="store_true",
                        help="Load model from MODEL_SAVE_PATH instead of training")
    parser.add_argument("--results_file", default="hotpotqa_results.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_gpu = torch.cuda.is_available()

    print("=" * 64)
    if use_gpu:
        print(f"  Training device : GPU  ({torch.cuda.get_device_name(0)})")
    else:
        print("  Training device : CPU  (no CUDA GPU detected)")
    print(f"  Effective batch : {args.batch_size} x {args.gradient_accumulation_steps}"
          f" = {args.batch_size * args.gradient_accumulation_steps}")
    print(f"  Epochs          : {args.num_epochs}   LR: 3e-5   Seed: {args.seed}")
    print("=" * 64)

    # ---- Load data
    train_data = load_hotpotqa("train")
    dev_data   = load_hotpotqa("validation")

    if args.max_train_samples and args.max_train_samples < len(train_data):
        random.seed(args.seed)
        train_data = random.sample(train_data, args.max_train_samples)
        print(f"  Sampled {len(train_data)} training examples (seed={args.seed})")
    if args.max_dev_samples and args.max_dev_samples < len(dev_data):
        dev_data = dev_data[:args.max_dev_samples]
        print(f"  Capped dev at {len(dev_data)} examples")

    # ---- Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    # ---- Train or load
    if args.skip_training and os.path.exists(MODEL_SAVE_PATH):
        print(f"\n--- Loading model from {MODEL_SAVE_PATH}/ ---")
        model     = AutoModelForQuestionAnswering.from_pretrained(MODEL_SAVE_PATH)
        tokenizer = AutoTokenizer.from_pretrained(MODEL_SAVE_PATH)
    else:
        print("\n--- Baseline 1: Fine-tuning RoBERTa on all paragraphs ---")
        model = train_qa_model(train_data, tokenizer, args)

    model.to(device)
    model.eval()

    # ---- Baseline 1: all paragraphs (oracle)
    print("\n--- Baseline 1: RoBERTa + All Paragraphs (oracle context) ---")
    preds_b1  = predict_all(dev_data, get_context_all_paragraphs,
                            model, tokenizer, device, label="B1-AllParagraphs")
    results_b1 = evaluate_predictions(dev_data, preds_b1)
    print(f"  EM: {results_b1['exact_match']:.2f}  F1: {results_b1['f1']:.2f}")

    # ---- Baseline 2: BM25
    print(f"\n--- Baseline 2: BM25 (top-{args.bm25_top_n}) + RoBERTa ---")
    bm25_fn   = lambda item: get_context_bm25(item, args.bm25_top_n)
    preds_b2  = predict_all(dev_data, bm25_fn,
                            model, tokenizer, device, label="B2-BM25")
    results_b2 = evaluate_predictions(dev_data, preds_b2)
    print(f"  EM: {results_b2['exact_match']:.2f}  F1: {results_b2['f1']:.2f}")

    # ---- Baseline 3: gold supporting paragraphs
    print("\n--- Baseline 3: Gold Supporting Paragraphs + RoBERTa ---")
    preds_b3  = predict_all(dev_data, get_context_supporting,
                            model, tokenizer, device, label="B3-Supporting")
    results_b3 = evaluate_predictions(dev_data, preds_b3)
    print(f"  EM: {results_b3['exact_match']:.2f}  F1: {results_b3['f1']:.2f}")

    # ---- Save results
    all_results = {
        "dataset": "hotpot_qa (distractor, yes/no excluded)",
        "baseline_1_roberta_all_paragraphs": results_b1,
        "baseline_2_bm25_roberta": {**results_b2, "bm25_top_n": args.bm25_top_n},
        "baseline_3_supporting_facts_roberta": results_b3,
        "config": {
            "model": MODEL_NAME,
            "num_epochs": args.num_epochs,
            "batch_size": args.batch_size,
            "gradient_accumulation_steps": args.gradient_accumulation_steps,
            "train_samples_used": len(train_data),
            "dev_samples_used": len(dev_data),
            "seed": args.seed,
            "device": str(device),
        },
    }
    with open(args.results_file, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved to {args.results_file}")

    # ---- Comparison table
    col_w = 46
    print("\n" + "=" * 64)
    print("FINAL RESULTS  --  HotpotQA validation set")
    print("=" * 64)
    print(f"  {'Baseline':<{col_w}}  {'EM':>7}  {'F1':>7}")
    print("  " + "-" * 62)
    rows = [
        ("1. RoBERTa + All Paragraphs (oracle context)", results_b1),
        (f"2. BM25 (top-{args.bm25_top_n}) + RoBERTa",   results_b2),
        ("3. Gold Supporting Paragraphs + RoBERTa",       results_b3),
    ]
    for name, res in rows:
        print(f"  {name:<{col_w}}  {res['exact_match']:>6.2f}%  {res['f1']:>6.2f}%")
    print("=" * 64)
    print(f"  (n = {len(dev_data)} dev examples, yes/no excluded)")


if __name__ == "__main__":
    main()

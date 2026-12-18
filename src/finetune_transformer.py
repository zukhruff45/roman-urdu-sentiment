"""Fine-tune a multilingual transformer (default: XLM-RoBERTa base).

Uses exactly the same cleaned data and 80/20 split as the baselines, so the
numbers are directly comparable. Needs a GPU: run it on Google Colab
(Runtime -> Change runtime type -> T4 GPU):

    !git clone https://github.com/<your-username>/roman-urdu-sentiment.git
    %cd roman-urdu-sentiment
    !pip install -q transformers
    !python -m src.finetune_transformer --model xlm-roberta-base

Writes results/transformer_<model>.json
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, f1_score
from torch.utils.data import DataLoader
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup)

from src.data import SEED, load, split
from src.preprocess import basic_clean

RESULTS = Path(__file__).resolve().parent.parent / "results"
LABELS = ["negative", "neutral", "positive"]
LABEL2ID = {l: i for i, l in enumerate(LABELS)}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def batches(tokenizer, texts, labels, batch_size, shuffle, max_len):
    data = list(zip(texts, labels))

    def collate(batch):
        t, y = zip(*batch)
        enc = tokenizer(list(t), truncation=True, max_length=max_len,
                        padding=True, return_tensors="pt")
        enc["labels"] = torch.tensor(y)
        return enc

    return DataLoader(data, batch_size=batch_size, shuffle=shuffle,
                      collate_fn=collate)


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    preds = []
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        preds.extend(model(**batch).logits.argmax(-1).cpu().tolist())
    return preds


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="xlm-roberta-base")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=128)
    args = ap.parse_args()

    set_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)

    train, test = split(load())
    # Hold out 10% of the training split for model selection across epochs.
    val = train.sample(frac=0.1, random_state=SEED)
    train = train.drop(val.index)

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=len(LABELS), id2label=dict(enumerate(LABELS)),
        label2id=LABEL2ID).to(device)

    def enc(df):
        return df["text"].map(basic_clean).tolist(), df["label"].map(LABEL2ID).tolist()

    tr_x, tr_y = enc(train)
    va_x, va_y = enc(val)
    te_x, te_y = enc(test)
    tr_loader = batches(tok, tr_x, tr_y, args.batch_size, True, args.max_len)
    va_loader = batches(tok, va_x, va_y, args.batch_size * 2, False, args.max_len)
    te_loader = batches(tok, te_x, te_y, args.batch_size * 2, False, args.max_len)

    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total = len(tr_loader) * args.epochs
    sched = get_linear_schedule_with_warmup(optim, int(0.1 * total), total)

    best_f1, best_state, history = -1.0, None, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        for step, batch in enumerate(tr_loader, 1):
            batch = {k: v.to(device) for k, v in batch.items()}
            loss = model(**batch).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
            sched.step()
            optim.zero_grad()
            running += loss.item()
            if step % 100 == 0:
                print(f"epoch {epoch} step {step}/{len(tr_loader)} "
                      f"loss {running / step:.4f}")
        val_f1 = f1_score(va_y, predict(model, va_loader, device), average="macro")
        history.append({"epoch": epoch, "train_loss": running / len(tr_loader),
                        "val_macro_f1": val_f1})
        print(f"epoch {epoch}: val macro-F1 {val_f1:.4f}")
        if val_f1 > best_f1:
            best_f1 = val_f1
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    pred = predict(model, te_loader, device)
    result = {
        "model": args.model,
        "hyperparameters": vars(args),
        "history": history,
        "test_accuracy": accuracy_score(te_y, pred),
        "test_macro_f1": f1_score(te_y, pred, average="macro"),
        "per_class": classification_report(te_y, pred, target_names=LABELS,
                                           output_dict=True, zero_division=0),
    }
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / f"transformer_{args.model.replace('/', '_')}.json"
    out.write_text(json.dumps(result, indent=2))
    print(f"Test accuracy {result['test_accuracy']:.4f} | "
          f"test macro-F1 {result['test_macro_f1']:.4f} -> {out}")


if __name__ == "__main__":
    main()

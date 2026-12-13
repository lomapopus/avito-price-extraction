"""Оценка готового RuBERT и смеси с базовой моделью на одних диалогах."""
import argparse
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from transformers import AutoTokenizer

from dataset import read_data, submit, training_set
from neural import ROOT, MODEL, Corpus, PriceModel, evaluate, infer
from solve import Batch, THRESHOLDS, predict, train_model

WEIGHT = 0.25


def restore(device):
    model = PriceModel()
    update = load_file(ROOT / "price.safetensors")
    if set(update) != {k for k, p in model.named_parameters() if p.requires_grad}:
        raise ValueError("Неполный набор параметров дообученной модели")
    model.load_state_dict(update, strict=False)
    return model.to(device)


def combined(batch, corpus, baseline, neural, weight=WEIGHT):
    if (not np.array_equal(batch.group, corpus.groups)
            or [item.price for item in batch.items] != corpus.prices):
        raise ValueError("Модели получили разные фрагменты")
    # В недвижимости и услугах добавление RuBERT не дало прироста.
    use_bert = np.array([chat.vertical in ("Goods", "Transport") for chat in batch.chats])
    w = weight * use_bert[batch.group]
    prob = (1 - w) * baseline + w * neural
    return predict(batch.chats, batch.best(prob), THRESHOLDS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--device", default="cpu", choices=["cpu", "mps", "cuda"])
    parser.add_argument("--submit", type=Path, help="Сохранить отдельный файл для test")
    args = parser.parse_args()
    torch.set_num_threads(4)
    val = read_data(args.data, "val")
    train = Batch(training_set(read_data(args.data, "train"), val))
    test = read_data(args.data, "test") if args.submit else []
    batch = Batch(val + test)
    base = train_model(train, batch)
    np.save(ROOT / "baseline_val.npy", base[batch.group < len(val)])
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    corpus = Corpus(batch.chats, tokenizer)
    prob = infer(restore(args.device), corpus, args.device)
    preds = {
        "baseline": predict(batch.chats, batch.best(base), THRESHOLDS),
        "neural": corpus.predictions(prob),
        "hybrid": combined(batch, corpus, base, prob),
    }
    for name, pred in preds.items():
        print(name)
        evaluate(val, pred[:len(val)])
        submit(ROOT / f"{name}_val.csv", val, pred[:len(val)])
    if not args.submit:
        # Сравниваем общий вес на val до выбора категорий для смешивания.
        for weight in (0, .15, .25, .35, .50, .75, 1):
            print(f"Общий вес RuBERT {weight:.0%}")
            mix = (1 - weight) * base + weight * prob
            evaluate(val, predict(val, batch.best(mix), THRESHOLDS))
    else:
        submit(args.submit, test, preds["hybrid"][len(val):])
        print(f"Проверено {len(test)} ответов в {args.submit}")


if __name__ == "__main__":
    main()

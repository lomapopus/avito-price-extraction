"""Дообучение RuBERT для выбора фрагмента покупателя с учётом всего торга."""
import argparse
import random
import re
from dataclasses import dataclass
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from safetensors.torch import save_file
from torch import nn
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from dataset import NONE, read_data, score, submit, training_set
from spans import extract

ROOT = Path("artifacts")
MODEL = ROOT / "rubert-tiny2"
SEED = 42
EPOCHS = 4
BATCH = 64
LIMIT = 160
TITLES = {"Goods": "товар", "Transport": "транспорт", "Realty": "недвижимость", "Services": "услуги"}
NOISE = re.compile(r"<[A-Z_]+(?:-#\d+)?>|\\u[0-9a-fA-F]{4}|\[MASK\]")


def marked(chat):
    """Текст модели отдельно от исходных фрагментов, включая пробелы и регистр."""
    parts, prices = [], []
    for seller, text in chat.messages:
        words = ["продавец:" if seller else "покупатель:"]
        cursor = 0
        if not seller:
            for start, end in extract(text):
                if cursor < start:
                    words.append(NOISE.sub(" ", text[cursor:start]).lower())
                price = text[start:end]
                prices.append(price)
                # При альтернативных границах обе версии получают свою метку.
                words.extend(("[MASK]", price.lower()))
                cursor = max(cursor, end)
        words.append(NOISE.sub(" ", text[cursor:]).lower())
        parts.append(" ".join(words))
    return " ".join(parts), prices


@dataclass
class Window:
    ids: list[int]
    # Позиция маски внутри окна и номер кандидата во всей выборке.
    markers: list[tuple[int, int]]


def windows(prefix, ids, positions, first, sep, limit=LIMIT):
    """Каждая маска обучает модель ровно один раз, даже в длинном диалоге."""
    room = limit - len(prefix) - 1
    j = 0
    while j < len(positions):
        start = max(0, min(positions[j] - room // 3, len(ids) - room))
        stop = start + room
        tags = []
        while j < len(positions) and (positions[j] < stop - room // 5 or stop >= len(ids)):
            tags.append((positions[j] - start + len(prefix), first + j))
            j += 1
        yield Window(prefix + ids[start:stop] + [sep], tags)


class Corpus:
    def __init__(self, chats, tokenizer):
        self.chats = chats
        self.examples, self.prices, self.groups = [], [], []
        prefixes = {v: [tokenizer.cls_token_id] + tokenizer.encode(name, add_special_tokens=False)
                    + [tokenizer.sep_token_id] for v, name in TITLES.items()}
        for idx, chat in enumerate(chats):
            text, prices = marked(chat)
            if not prices:
                continue
            ids = tokenizer.encode(text, add_special_tokens=False, verbose=False)
            positions = [i for i, t in enumerate(ids) if t == tokenizer.mask_token_id]
            if len(positions) != len(prices):
                raise ValueError(f"Ошибка разметки масок {chat.id}")
            self.examples.extend(windows(prefixes[chat.vertical], ids, positions,
                                         len(self.prices), tokenizer.sep_token_id))
            self.prices.extend(prices)
            self.groups.extend([idx] * len(prices))
        self.examples.sort(key=lambda x: len(x.ids))
        print(f"{len(chats)} диалогов, {len(self.examples)} окон, {len(self.prices)} кандидатов")

    def predictions(self, prob, threshold=0.5):
        best = [(threshold, NONE)] * len(self.chats)
        for group, price, p in zip(self.groups, self.prices, prob, strict=True):
            if p > best[group][0]:
                best[group] = p, price
        return [s for _, s in best]


def batches(data, training=False):
    chunks = [data.examples[i:i+BATCH] for i in range(0, len(data.examples), BATCH)]
    if training:
        random.shuffle(chunks)
    for chunk in chunks:
        width = (len(chunk[-1].ids) + 15) // 16 * 16
        ids = np.zeros((len(chunk), width), dtype=np.int64)
        rows, cols, indices = [], [], []
        for row, ex in enumerate(chunk):
            ids[row, :len(ex.ids)] = ex.ids
            for col, idx in ex.markers:
                rows.append(row)
                cols.append(col)
                indices.append(idx)
        yield torch.from_numpy(ids), (rows, cols), indices


class PriceModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.bert = AutoModel.from_pretrained(MODEL, local_files_only=True, add_pooling_layer=False)
        self.bert.embeddings.requires_grad_(False)
        self.head = nn.Sequential(nn.Dropout(.15), nn.Linear(self.bert.config.hidden_size, 1))

    def forward(self, ids):
        hidden = self.bert(input_ids=ids, attention_mask=ids.ne(0)).last_hidden_state
        return self.head(hidden).squeeze(-1)


@torch.inference_mode()
def infer(model, data, device):
    model.eval()
    result = np.empty(len(data.prices), dtype=np.float32)
    for ids, loc, indices in batches(data):
        result[indices] = model(ids.to(device)).sigmoid().cpu().numpy()[loc]
    return result


def evaluate(chats, pred):
    results = score(chats, pred)
    f1 = np.array([s[-1] for s in results.values()])
    print(" ".join(f"{v}={s:.4f}" for v, s in zip(results, f1)), f"macro={f1.mean():.6f}")
    return f1.mean()


def fit(train, val, device):
    model = PriceModel().to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW([
        {"params": model.bert.encoder.parameters(), "lr": 6e-5},
        {"params": model.head.parameters(), "lr": 8e-4},
    ], weight_decay=.01)
    steps = EPOCHS * ((len(train.examples) + BATCH - 1) // BATCH)
    schedule = get_linear_schedule_with_warmup(optimizer, steps // 10, steps)
    labels = np.array([train.chats[g].target == s for g, s in zip(train.groups, train.prices)], np.float32)
    best = -1
    for epoch in range(1, EPOCHS+1):
        model.train()
        start = monotonic()
        for step, (ids, loc, indices) in enumerate(batches(train, training=True), 1):
            # Маска на CPU исключает из потерь слова контекста и добавочный паддинг.
            gold = np.zeros(ids.shape, np.float32)
            weights = np.zeros_like(gold)
            gold[loc] = labels[indices]
            weights[loc] = 1
            optimizer.zero_grad(set_to_none=True)
            logits = model(ids.to(device))
            loss = nn.functional.binary_cross_entropy_with_logits(
                logits, torch.from_numpy(gold).to(device),
                weight=torch.from_numpy(weights).to(device), reduction="sum") / len(indices)
            loss.backward()
            nn.utils.clip_grad_norm_(params, 1.)
            optimizer.step()
            schedule.step()
            if step == 10 or step % 100 == 0:
                print(f"epoch={epoch} step={step} loss={loss.item():.4f} t={monotonic()-start:.1f}s")
        prob = infer(model, val, device)
        np.save(ROOT / f"epoch{epoch}.npy", prob)
        pred = val.predictions(prob)
        metric = evaluate(val.chats, pred)
        if metric > best:
            best = metric
            print(f"Выбрана эпоха {epoch}")
            save_file({n: p.detach().cpu().contiguous() for n, p in model.named_parameters()
                       if p.requires_grad}, ROOT / "price.safetensors", metadata={"epoch": str(epoch)})
            np.save(ROOT / "neural_val.npy", prob)
            submit(ROOT / "neural_val.csv", val.chats, pred)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--device", default="cpu", choices=["cpu", "mps", "cuda"])
    args = parser.parse_args()
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    val = read_data(args.data, "val")
    train = training_set(read_data(args.data, "train"), val)
    fit(Corpus(train, tokenizer), Corpus(val, tokenizer), args.device)


if __name__ == "__main__":
    main()

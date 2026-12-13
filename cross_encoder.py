"""Специализированный Cross-Encoder для Services. Тестовая выборка не используется."""
import argparse
from hashlib import sha256
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch import nn
from transformers import AutoModel, AutoTokenizer

from dataset import score
from service_pairs import BASE, LENGTH, OUT, SEED, answers, datasets, encode, verify_model


def load_bert():
    verify_model()
    return AutoModel.from_pretrained(BASE, local_files_only=True, weights_only=True,
                                     add_pooling_layer=False, attn_implementation="eager")


@torch.no_grad()
def prepare(bert, items, device):
    # Замороженные слои одинаковы в обоих опытах. Кэшируем вход последнего слоя.
    tokenizer = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
    records = [encode(p, tokenizer) for p in items]
    signature = sha256(Path("base.sha256").read_bytes() + repr(records).encode()).hexdigest()
    path = OUT / "hidden.safetensors"
    if path.exists():
        with safe_open(path, framework="pt") as f:
            if f.metadata()["inputs"] == signature:
                print("Использован кэш признаков")
                return load_file(path)

    bert.eval().to(device)
    ids = torch.zeros((len(items), LENGTH), dtype=torch.long)
    segments = torch.zeros_like(ids)
    positions = torch.empty(len(items), dtype=torch.long)
    for i, (tokens, split, position) in enumerate(records):
        ids[i, :len(tokens)] = torch.tensor(tokens)
        segments[i, split:len(tokens)] = 1
        positions[i] = position
    hidden = torch.empty((*ids.shape, bert.config.hidden_size), dtype=torch.float16)
    start = monotonic()
    for i in range(0, len(items), 32):
        sl = slice(i, i + 32)
        h = bert(input_ids=ids[sl].to(device), attention_mask=ids[sl].ne(0).to(device),
                 token_type_ids=segments[sl].to(device)).last_hidden_state
        hidden[sl] = h.half().cpu()
        if i % 640 == 0:
            print(f"RuBERT {i+len(h)}/{len(items)} за {monotonic()-start:.1f} с")
    if not torch.isfinite(hidden).all():
        raise ValueError("Некорректные значения в кэше")
    data = {"hidden": hidden, "valid": ids.ne(0), "position": positions}
    save_file(data, path, metadata={"inputs": signature})
    return data


def prepare_data(path, device):
    OUT.mkdir(exist_ok=True, parents=True)
    val, services, parts = datasets(path)
    items = sum(parts, [])
    bert = load_bert()
    last = bert.encoder.layer.pop(-1)
    print("Слои, блоки для обучения, пары", len(bert.encoder.layer), 1, list(map(len, parts)))
    cache = prepare(bert, items, device)
    return val, services, parts, cache, last


def training_batches(real, synthetic, augmented, seed):
    """На каждые 48 общих пар добавляем 16 реальных либо синтетических."""
    rng = np.random.default_rng(seed)
    y = np.array([p.positive for p in real + synthetic])
    primary = np.arange(len(real))
    extra = np.arange(len(real), len(y)) if augmented else primary
    n = min(y[primary].sum() // 12, (~y[primary]).sum() // 36)
    common = [rng.permutation(primary[y[primary] == label])[:n*k].reshape(n, k)
              for label, k in [(True, 12), (False, 36)]]
    supplements = [rng.choice(extra[y[extra] == label], size=(n, k), replace=False)
                   for label, k in [(True, 4), (False, 12)]]
    return np.column_stack(common + supplements)


class CrossEncoder(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.layer = layer
        self.classifier = nn.Sequential(nn.Dropout(.2), nn.Linear(768 * 3, 1))

    def forward(self, hidden, valid, position):
        attention = (~valid[:, None, None, :]).float() * -10000
        output = self.layer(hidden.float(), attention_mask=attention)[0]
        rows = torch.arange(len(output), device=output.device)
        features = torch.cat((output[:, 0], output[rows, position], output[rows, position+1]), dim=1)
        return self.classifier(features).flatten()


def train_one(last, cache, parts, services, augmented, device, seed):
    from copy import deepcopy
    torch.manual_seed(seed)
    real, synthetic, held = parts
    name = "augmented" if augmented else "real"
    model = CrossEncoder(deepcopy(last)).to(device)
    optimizer = torch.optim.AdamW([{"params": model.layer.parameters(), "lr": 3e-5},
                                   {"params": model.classifier.parameters(), "lr": 4e-4}],
                                  weight_decay=.01)
    y = torch.tensor([p.positive for p in real + synthetic], dtype=torch.float32)

    def forward(indices):
        return model(*(cache[key][indices].to(device) for key in ("hidden", "valid", "position")))

    start = monotonic()
    for epoch in range(1, 4):
        model.train()
        for idx in training_batches(real, synthetic, augmented, seed+epoch):
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.binary_cross_entropy_with_logits(forward(idx), y[idx].to(device))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            prob = np.concatenate([forward(slice(i, i+64)).sigmoid().cpu().numpy()
                                   for i in range(len(y), len(y)+len(held), 64)])
        if not np.isfinite(prob).all():
            raise ValueError("Нечисловые прогнозы")
        pred = answers(services, held, prob)
        print(name, seed, epoch, "P T C F1", score(services, pred)["Services"],
              f"t={monotonic()-start:.1f}s")
    save_file({n: p.detach().cpu().contiguous() for n,p in model.named_parameters()},
              OUT / f"{name}_{seed}.safetensors")
    np.save(OUT / f"{name}_{seed}.npy", prob)
    return prob


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    parser.add_argument("--seeds", nargs="+", type=int, default=[SEED])
    args = parser.parse_args()
    torch.set_num_threads(4)
    _, services, parts, cache, last = prepare_data(args.data, args.device)
    for augmented in (False, True):
        for seed in args.seeds:
            train_one(last, cache, parts, services, augmented, args.device, seed)


if __name__ == "__main__":
    main()

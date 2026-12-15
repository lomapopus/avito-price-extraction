"""Модели Level-1 (4 трансформера + токенизация) и Level-2 (HierChatSM)."""
from __future__ import annotations

import copy
import random
import re
import time
from bisect import bisect_left, bisect_right
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit, logit
from torch import nn

from dataset import VERTICALS, sha256_file
from spans import extract

SEED = 42
N_VERTICALS = len(VERTICALS)
CLEAN_5 = ("ruroberta_large", "ruroberta_large_deep", "cross_enc_roberta", "mdeberta_v3_nli", "hgb")
TITLES = {"Goods": "Товар", "Transport": "Транспорт", "Realty": "Недвижимость", "Services": "Услуги"}

_ROBERTA_REPO = "ai-forever/ruRoberta-large"
_ROBERTA_REV = "5192d064ca6ac67c14c40e017ce41612e010f05f"

ROBERTA_SPECS = {
    "ruroberta_large": dict(
        hf_repo=_ROBERTA_REPO, revision=_ROBERTA_REV, local_tok="artifacts/ruroberta-large",
        limit=384, frozen_layers=16, epochs=4, lr=3.0e-5, batch=24,
        service_boost=1.3, seed_offset=300, msd=False, llrd=0.88,
    ),
    "ruroberta_large_deep": dict(
        hf_repo=_ROBERTA_REPO, revision=_ROBERTA_REV, local_tok="artifacts/ruroberta-large",
        limit=512, frozen_layers=12, epochs=4, lr=2.5e-5, batch=16,
        service_boost=1.4, seed_offset=700, msd=True, llrd=0.90,
    ),
}

CROSS_ENC_SPEC = dict(
    tag="cross_enc_roberta", hf_repo=_ROBERTA_REPO, revision=_ROBERTA_REV,
    local_tok="artifacts/ruroberta-large", length=160, frozen_layers=18,
    epochs=4, batch=48, lr=3.0e-5, service_boost=1.4, seed_offset=500,
)

DEBERTA_SPEC = dict(
    tag="mdeberta_v3_nli", hf_repo="MoritzLaurer/mDeBERTa-v3-base-mnli-xnli",
    revision="8adb042d524ecd5c26d3e3ba0e3fbcf7e2d0864c", local_tok="artifacts/mdeberta-v3-nli",
    limit=384, frozen_layers=4, epochs=4, batch=24, lr=2.5e-5, llrd=0.92,
    service_boost=1.4, seed_offset=800,
)

_SPAN_NOISE = re.compile(r"<[A-Z_]+(?:-#\d+)?>|\\u[0-9a-fA-F]{4}|\[(?:CLS|SEP|MASK|PAD|UNK)\]|</?s>")


def make_noise_regex(mask_token: str) -> re.Pattern:
    escaped = re.escape(mask_token)
    return re.compile(rf"<[A-Z_]+(?:-#\d+)?>|\\u[0-9a-fA-F]{{4}}|\[(?:CLS|SEP|MASK|PAD|UNK)\]|</?s>|{escaped}")


# ---------- Токенизация (Full-chat [MASK], Pairwise Cross-Encoder, Span-pooling без [MASK]) ----------

_TOKENIZER_HASHES = {
    _ROBERTA_REV: {
        "config.json": "1bc9499cf09ba05af5a908da6ddf9e680a72f35b644249cf34e70ec6cf155861",
        "merges.txt": "61f573509477d178c8c2536b4d4ad70124a9569fdd216745959a0d0ea94beb7e",
        "vocab.json": "94a07892e0d499b4b025bc53e414c958b4cc7716f8a6edb9bbb9aee9d98f8817",
    },
    DEBERTA_SPEC["revision"]: {
        "config.json": "4e4430c95100d613df80fa01276f231931e1b535557cf62fbb3cc50323e50cca",
        "added_tokens.json": "fb697283833d25e2c711f1bc37730ecd8b20f4bd5f015db1d84aefe0adc9155a",
        "special_tokens_map.json": "9463f61e1b109a8eb4688b829260d7c6b1e6dff04c98ff7269bb89e2b92369b9",
        "spm.model": "13c8d666d62a7bc4ac8f040aab68e942c861f93303156cc28f5c7e885d86d6e3",
        "tokenizer.json": "3aca3ce69a0a35aeb144a52c4f1d41c4246b8785f8f398315cc8fb6b24057810",
        "tokenizer_config.json": "df9fd3a4482cc4a866788244824573fab8e74dadd1609d4f0e5997f9e96921dc",
    },
}


def load_tokenizer(spec: dict):
    """Локальный комплект или кэш Hugging Face фиксированной ревизии, без весов модели."""
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer

    revision = spec["revision"]
    files = _TOKENIZER_HASHES[revision]
    root = Path(spec["local_tok"])
    if not all((root / name).is_file() for name in files):
        for name in files:
            path = hf_hub_download(repo_id=spec["hf_repo"], filename=name, revision=revision)
            root = Path(path).parent
    for name, expected in files.items():
        if sha256_file(root / name) != expected:
            raise ValueError(f"Неверная SHA-256 для {root / name} (ревизия {revision})")
    return AutoTokenizer.from_pretrained(root, local_files_only=True, use_fast=True)


def _marked_cased(chat, mask_token: str, noise_re: re.Pattern) -> tuple[str, list[str]]:
    parts, prices = [], []
    for seller, text in chat.messages:
        words = ["Продавец:" if seller else "Покупатель:"]
        cursor = 0
        if not seller:
            for start, end in extract(text):
                if cursor < start:
                    words.append(noise_re.sub(" ", text[cursor:start]))
                price = text[start:end]
                prices.append(price)
                words.extend((mask_token, price))
                cursor = max(cursor, end)
        words.append(noise_re.sub(" ", text[cursor:]))
        parts.append(" ".join(words))
    return " ".join(parts), prices


def encode_masked_corpus(chats, tokenizer, limit: int, weights=None, folds=None, is_orig=None, allow_masks=None):
    """Токенизация всего чата со вставкой [MASK] перед каждым кандидатом покупателя."""
    mask_tok = tokenizer.mask_token
    noise_re = make_noise_regex(mask_tok)
    cls_id = int(tokenizer.cls_token_id if tokenizer.cls_token_id is not None else tokenizer.bos_token_id)
    sep_id = int(tokenizer.sep_token_id if tokenizer.sep_token_id is not None else tokenizer.eos_token_id)
    mask_id = int(tokenizer.mask_token_id)
    prefixes = {v: [cls_id] + tokenizer.encode(name, add_special_tokens=False) + [sep_id] for v, name in TITLES.items()}
    v_map = {v: i for i, v in enumerate(VERTICALS)}

    windows, prices, groups = [], [], []
    for idx, chat in enumerate(chats):
        text, c_prices = _marked_cased(chat, mask_tok, noise_re)
        if not c_prices:
            continue
        ids = tokenizer.encode(text, add_special_tokens=False)
        positions = [i for i, t in enumerate(ids) if t == mask_id]
        if len(positions) != len(c_prices):
            raise ValueError(f"Mask mismatch {chat.id}: {len(positions)} != {len(c_prices)}")
        prefix = prefixes[chat.vertical]
        room = limit - len(prefix) - 1
        if room < 32:
            raise ValueError("Слишком короткое окно")
        w = 1.0 if weights is None else float(weights[idx])
        f = -1 if folds is None else int(folds[idx])
        o = 1 if is_orig is None else int(is_orig[idx])
        a = 31 if allow_masks is None else int(allow_masks[idx])
        first = len(prices)
        j = 0
        while j < len(positions):
            start = max(0, min(positions[j] - room // 3, len(ids) - room))
            stop = start + room
            tags = []
            while j < len(positions) and (positions[j] < stop - room // 5 or stop >= len(ids)):
                tags.append([int(positions[j] - start + len(prefix)), int(first + j)])
                j += 1
            windows.append({
                "ids": [int(x) for x in (prefix + ids[start:stop] + [sep_id])],
                "m": tags, "v": v_map[chat.vertical], "w": w, "f": f, "o": o, "a": a,
            })
        prices.extend(c_prices)
        groups.extend([idx] * len(c_prices))
    windows.sort(key=lambda x: len(x["ids"]))
    return windows, prices, groups


def build_pairs_aligned(chats, noise_re: re.Pattern):
    """Пары (кандидат, локальный контекст) строго в порядке Batch.items."""
    items = []
    for g, c in enumerate(chats):
        turns = [("Продавец: " if s else "Покупатель: ") + noise_re.sub(" ", t) for s, t in c.messages]
        for i, (side, text) in enumerate(c.messages):
            if side:
                continue
            for a, b in extract(text):
                price = text[a:b]
                before = " ".join(turns[:i] + ["Покупатель: " + noise_re.sub(" ", text[:a])])
                after = " ".join([noise_re.sub(" ", text[b:])] + turns[i + 1:])
                items.append((g, c.vertical, price, before[-600:], after[:600]))
    return items


def encode_pair(item, tokenizer, length: int) -> tuple[list[int], int]:
    _, vertical, price, left_s, right_s = item
    cls_id = int(tokenizer.cls_token_id if tokenizer.cls_token_id is not None else tokenizer.bos_token_id)
    sep_id = int(tokenizer.sep_token_id if tokenizer.sep_token_id is not None else tokenizer.eos_token_id)
    mask_id = int(tokenizer.mask_token_id)
    enc = lambda s: tokenizer.encode(s, add_special_tokens=False)

    p_ids = enc(price)[:14]
    prefix = [cls_id] + enc(f"{TITLES[vertical]} | Цена: ") + p_ids + [sep_id]
    left, right = enc(left_s), enc(right_s)
    room = length - len(prefix) - len(p_ids) - 2
    nleft = min(len(left), max(room // 2, room - len(right)))
    mask_pos = len(prefix) + nleft
    tokens = [int(t) for t in (prefix + left[len(left) - nleft:] + [mask_id] + p_ids + right[:max(0, room - nleft)] + [sep_id])[:length]]
    return tokens, int(min(mask_pos, len(tokens) - 2))


def encode_span_corpus(chats, tokenizer, limit: int, weights=None, folds=None, is_orig=None, allow_masks=None):
    """Токенизация без [MASK] с точными границами токенов спана для mDeBERTa-v3-NLI."""
    cls_id, sep_id = int(tokenizer.cls_token_id), int(tokenizer.sep_token_id)
    prefixes = {v: [cls_id] + tokenizer.encode(name, add_special_tokens=False) + [sep_id] for v, name in TITLES.items()}
    v_map = {v: i for i, v in enumerate(VERTICALS)}

    windows, prices, groups = [], [], []
    for idx, chat in enumerate(chats):
        ids: list[int] = []
        cand_spans: list[tuple[int, int]] = []
        c_prices: list[str] = []
        for seller, text in chat.messages:
            role = "Продавец: " if seller else "Покупатель: "
            cleaned = _SPAN_NOISE.sub(lambda m: " " * len(m[0]), text)
            # Длинную реплику сначала размечаем целиком. В модель попадут только окна limit.
            enc = tokenizer(
                role + cleaned, add_special_tokens=False, verbose=False,
                return_offsets_mapping=True, return_attention_mask=False, return_token_type_ids=False,
            )
            base = len(ids)
            ids.extend(int(t) for t in enc["input_ids"])
            starts = [a - len(role) for a, _ in enc["offset_mapping"]]
            ends = [b - len(role) for _, b in enc["offset_mapping"]]
            if seller:
                continue
            for a, b in extract(text):
                ti = min(bisect_right(ends, a), len(starts) - 1)
                tj = max(ti, bisect_left(starts, b) - 1)
                cand_spans.append((base + ti, base + tj))
                c_prices.append(text[a:b])
        if not c_prices:
            continue

        prefix = prefixes[chat.vertical]
        room = limit - len(prefix) - 1
        first = len(prices)
        w = 1.0 if weights is None else float(weights[idx])
        f = -1 if folds is None else int(folds[idx])
        o = 1 if is_orig is None else int(is_orig[idx])
        a_mask = 31 if allow_masks is None else int(allow_masks[idx])

        j = 0
        while j < len(cand_spans):
            ti0, tj0 = cand_spans[j]
            start = max(0, min(ti0 - room // 3, len(ids) - room))
            stop = min(len(ids), start + room)
            if tj0 >= stop:
                start = max(0, min(tj0 - room + 8, len(ids) - room))
                stop = min(len(ids), start + room)
            tags = []
            while j < len(cand_spans):
                ti, tj = cand_spans[j]
                if ti >= start and tj < stop and (tj < stop - room // 6 or stop >= len(ids) or not tags):
                    tags.append([int(ti - start + len(prefix)), int(tj - start + len(prefix)), int(first + j)])
                    j += 1
                else:
                    break
            windows.append({
                "ids": prefix + ids[start:stop] + [sep_id],
                "m": tags, "v": v_map[chat.vertical], "w": w, "f": f, "o": o, "a": a_mask,
            })
        prices.extend(c_prices)
        groups.extend([idx] * len(c_prices))
    windows.sort(key=lambda x: len(x["ids"]))
    return windows, prices, groups


# ---------- Архитектуры нейросетей и вспомогательные функции обучения ----------

class TopBackboneHead(nn.Module):
    """Верхние обучаемые слои RoBERTa + голова по [h[MASK], h[MASK+1], h[CLS]]."""

    def __init__(self, top_layers: nn.ModuleList, hidden_size: int, msd: bool = False):
        super().__init__()
        self.layers = copy.deepcopy(top_layers).float()
        self.msd = msd
        self.ln = nn.LayerNorm(hidden_size * 3)
        if msd:
            self.drops = nn.ModuleList([nn.Dropout(p) for p in (0.10, 0.15, 0.20, 0.25, 0.30)])
            self.proj = nn.Sequential(nn.Linear(hidden_size * 3, 256), nn.GELU())
            self.out = nn.Linear(256, 1)
        else:
            self.head = nn.Sequential(
                self.ln, nn.Dropout(0.15), nn.Linear(hidden_size * 3, 256),
                nn.GELU(), nn.Dropout(0.15), nn.Linear(256, 1),
            )
        self.none_bias = nn.Parameter(torch.zeros(N_VERTICALS))

    def head_parameters(self):
        return [p for n, p in self.named_parameters() if not n.startswith("layers.")]

    def forward(self, h, attn_mask, rows, cols):
        for layer in self.layers:
            out = layer(h, attention_mask=attn_mask)
            h = out[0] if isinstance(out, tuple) else out
        next_cols = torch.clamp(cols + 1, max=h.size(1) - 1)
        feat = torch.cat([h[rows, cols], h[rows, next_cols], h[rows, 0]], dim=-1)
        if self.msd:
            x = self.ln(feat)
            return (sum(self.out(self.proj(d(x))) for d in self.drops) / len(self.drops)).squeeze(-1)
        return self.head(feat).squeeze(-1)


class CrossEncoderTop(nn.Module):
    """Верхние слои Pairwise Cross-Encoder (чистый BCE)."""

    def __init__(self, top_layers: nn.ModuleList, hidden_size: int):
        super().__init__()
        self.layers = copy.deepcopy(top_layers).float()
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_size * 3), nn.Dropout(0.20), nn.Linear(hidden_size * 3, 256),
            nn.GELU(), nn.Dropout(0.15), nn.Linear(256, 1),
        )

    def forward(self, h, attn_mask, pos):
        for layer in self.layers:
            out = layer(h, attention_mask=attn_mask)
            h = out[0] if isinstance(out, tuple) else out
        rows = torch.arange(h.size(0), device=h.device)
        next_pos = torch.clamp(pos + 1, max=h.size(1) - 1)
        feat = torch.cat([h[:, 0], h[rows, pos], h[rows, next_pos]], dim=-1)
        return self.head(feat).squeeze(-1)


class DebertaSpanNet(nn.Module):
    """mDeBERTa-v3-NLI с пулингом точных границ спана [h[start], h[end], h[CLS]] + MSD."""

    def __init__(self, base_encoder, frozen_layers: int = 4):
        super().__init__()
        self.encoder = copy.deepcopy(base_encoder)
        for p in self.encoder.embeddings.parameters():
            p.requires_grad = False
        for lyr in self.encoder.encoder.layer[:frozen_layers]:
            for p in lyr.parameters():
                p.requires_grad = False
        d = self.encoder.config.hidden_size
        self.ln = nn.LayerNorm(d * 3)
        self.drops = nn.ModuleList([nn.Dropout(p) for p in (0.10, 0.15, 0.20, 0.25, 0.30)])
        self.proj = nn.Sequential(nn.Linear(d * 3, 256), nn.GELU())
        self.out = nn.Linear(256, 1)
        self.none_bias = nn.Parameter(torch.zeros(N_VERTICALS))

    def forward(self, ids, attn_mask, rows, starts, ends):
        h = self.encoder(input_ids=ids, attention_mask=attn_mask).last_hidden_state
        x = self.ln(torch.cat([h[rows, starts], h[rows, ends], h[rows, 0]], dim=-1))
        return (sum(self.out(self.proj(d(x))) for d in self.drops) / len(self.drops)).squeeze(-1)


def chat_softmax_loss(
    logits: torch.Tensor,
    gold: torch.Tensor,
    m_weights: torch.Tensor,
    none_bias: torch.Tensor,
    chat_meta: tuple,
) -> torch.Tensor:
    """Комбинированная потеря BCE + 0.35 * Chat-Softmax-with-NONE."""
    lf = logits.float()
    bce = (nn.functional.binary_cross_entropy_with_logits(lf, gold, reduction="none") * m_weights).sum() / m_weights.sum().clamp_min(1.0)
    bs_m, max_m, slot_r, slot_c, win_v, win_w = chat_meta
    dev = lf.device
    sr, sc, wv, ww = slot_r.to(dev), slot_c.to(dev), win_v.to(dev), win_w.to(dev)
    neg_inf = -1e4
    cand_mat = torch.full((bs_m, max_m), neg_inf, device=dev, dtype=torch.float32)
    cand_mat[sr, sc] = lf
    pos_mat = torch.full((bs_m, max_m), neg_inf, device=dev, dtype=torch.float32)
    pos_mask = gold > 0.5
    if pos_mask.any():
        pos_mat[sr[pos_mask], sc[pos_mask]] = lf[pos_mask]
    nb = none_bias[wv].unsqueeze(1)
    lse_all = torch.logsumexp(torch.cat([nb, cand_mat], dim=1), dim=1)
    has_pos = (pos_mat > neg_inf + 1.0).any(dim=1)
    target_lse = torch.where(has_pos, torch.logsumexp(pos_mat, dim=1), nb.squeeze(1))
    c_loss = ((lse_all - target_lse) * ww).sum() / ww.sum().clamp_min(1.0)
    return bce + 0.35 * c_loss


@torch.inference_mode()
def verify_split_equiv(model, frozen_layers: int, pad_id: int):
    """Проверяет, что разбиение замороженных и обучаемых слоёв даёт max_diff == 0."""
    model.eval().cpu()
    t_cls, t_sep = (1 if pad_id != 1 else 101), (2 if pad_id != 2 else 102)
    ids = torch.tensor([[t_cls, 10, 20, 30, t_sep, pad_id, pad_id]], dtype=torch.long)
    ref = model(input_ids=ids, attention_mask=ids.ne(pad_id).long()).last_hidden_state
    ext = (~ids.ne(pad_id)[:, None, None, :]).float() * -10000.0
    h = model.embeddings(input_ids=ids)
    for lyr in model.encoder.layer[:frozen_layers]:
        out = lyr(h, attention_mask=ext)
        h = out[0] if isinstance(out, tuple) else out
    for lyr in model.encoder.layer[frozen_layers:]:
        out = lyr(h, attention_mask=ext)
        h = out[0] if isinstance(out, tuple) else out
    diff = float((ref - h).abs().max().item())
    print(f"Split equivalence check max_diff={diff:.2e}", flush=True)
    if diff > 1e-3:
        raise RuntimeError(f"Split mismatch: max_diff={diff}")


@torch.inference_mode()
def cache_bottom_layers(model, wins: list[dict], frozen_layers: int, pad_id: int, amp_dtype, bs: int = 64):
    model.eval().cuda()
    bottom = model.encoder.layer[:frozen_layers]
    cached = [None] * len(wins)
    t0 = time.monotonic()
    for start in range(0, len(wins), bs):
        chunk = wins[start:start + bs]
        width = (len(chunk[-1]["ids"]) + 15) // 16 * 16
        ids = np.full((len(chunk), width), pad_id, dtype=np.int64)
        lens = []
        for r, w in enumerate(chunk):
            l = len(w["ids"])
            ids[r, :l] = w["ids"]
            lens.append(l)
        ids_t = torch.from_numpy(ids).cuda()
        ext = (~ids_t.ne(pad_id)[:, None, None, :]).to(amp_dtype) * -10000.0
        with torch.autocast("cuda", dtype=amp_dtype):
            h = model.embeddings(input_ids=ids_t)
            for lyr in bottom:
                out = lyr(h, attention_mask=ext)
                h = out[0] if isinstance(out, tuple) else out
        h_cpu = h.to(torch.float16).cpu().numpy()
        for r, l in enumerate(lens):
            cached[start + r] = h_cpu[r, :l].copy()
        if start % (bs * 80) == 0 or start + bs >= len(wins):
            print(f"  cached {min(start + bs, len(wins))}/{len(wins)} windows in {time.monotonic() - t0:.1f}s", flush=True)
    return cached


def iter_cached_batches(wins, cached_h, order_indices, training: bool = False, batch_size: int = 24):
    idxs = sorted(order_indices, key=lambda i: len(wins[i]["ids"]))
    chunks = [idxs[i:i + batch_size] for i in range(0, len(idxs), batch_size)]
    if training:
        random.shuffle(chunks)
    for chunk in chunks:
        width = (len(wins[chunk[-1]]["ids"]) + 15) // 16 * 16
        bs, d = len(chunk), cached_h[chunk[0]].shape[1]
        h_batch = np.zeros((bs, width, d), dtype=np.float16)
        valid = np.zeros((bs, width), dtype=bool)
        max_m = max(len(wins[i]["m"]) for i in chunk)
        rows, cols, cand_idxs, m_weights, slot_r, slot_c = [], [], [], [], [], []
        win_v, win_w = np.empty(bs, dtype=np.int64), np.empty(bs, dtype=np.float32)
        for r, i in enumerate(chunk):
            w = wins[i]
            l = len(w["ids"])
            h_batch[r, :l] = cached_h[i]
            valid[r, :l] = True
            win_v[r], win_w[r] = w["v"], w["w"]
            for k, (col, cidx) in enumerate(w["m"]):
                rows.append(r); cols.append(col); cand_idxs.append(cidx)
                m_weights.append(w["w"]); slot_r.append(r); slot_c.append(k)
        yield (
            torch.from_numpy(h_batch), torch.from_numpy(valid),
            torch.tensor(rows, dtype=torch.long), torch.tensor(cols, dtype=torch.long),
            np.asarray(cand_idxs, dtype=np.int64), torch.tensor(m_weights, dtype=torch.float32),
            (bs, max_m, torch.tensor(slot_r, dtype=torch.long), torch.tensor(slot_c, dtype=torch.long),
             torch.from_numpy(win_v), torch.from_numpy(win_w)),
        )


@torch.inference_mode()
def infer_cached(model, wins, cached_h, order_indices, n_prices: int, amp_dtype) -> np.ndarray:
    model.eval()
    result = np.full(n_prices, np.nan, dtype=np.float32)
    for h_b, valid, rows, cols, cidxs, _, _ in iter_cached_batches(wins, cached_h, order_indices, training=False, batch_size=48):
        am = (~valid[:, None, None, :]).to(device="cuda", dtype=amp_dtype) * -10000.0
        with torch.autocast("cuda", dtype=amp_dtype):
            logits = model(h_b.to(device="cuda", dtype=amp_dtype), am, rows.cuda(), cols.cuda())
        result[cidxs] = logits.float().sigmoid().cpu().numpy()
    return result


@torch.inference_mode()
def cache_pairs(model, encoded, frozen_layers: int, pad_id: int, amp_dtype, bs: int = 128):
    model.eval().cuda()
    bottom = model.encoder.layer[:frozen_layers]
    n = len(encoded)
    cached = [None] * n
    positions = np.empty(n, dtype=np.int64)
    order = sorted(range(n), key=lambda i: len(encoded[i][0]))
    t0 = time.monotonic()
    for start in range(0, n, bs):
        idxs = order[start:start + bs]
        width = (len(encoded[idxs[-1]][0]) + 15) // 16 * 16
        ids = np.full((len(idxs), width), pad_id, dtype=np.int64)
        lens = []
        for r, i in enumerate(idxs):
            toks, pos = encoded[i]
            ids[r, :len(toks)] = toks
            positions[i] = pos
            lens.append(len(toks))
        ids_t = torch.from_numpy(ids).cuda()
        ext = (~ids_t.ne(pad_id)[:, None, None, :]).to(amp_dtype) * -10000.0
        with torch.autocast("cuda", dtype=amp_dtype):
            h = model.embeddings(input_ids=ids_t)
            for lyr in bottom:
                out = lyr(h, attention_mask=ext)
                h = out[0] if isinstance(out, tuple) else out
        h_cpu = h.to(torch.float16).cpu().numpy()
        for r, (i, l) in enumerate(zip(idxs, lens)):
            cached[i] = h_cpu[r, :l].copy()
        if start % (bs * 40) == 0 or start + bs >= n:
            print(f"  cached pairs {min(start + bs, n)}/{n} in {time.monotonic() - t0:.1f}s", flush=True)
    return cached, positions


def iter_pair_batches(cached_h, positions, indices, training: bool = False, batch_size: int = 48):
    idxs = sorted(indices, key=lambda i: cached_h[i].shape[0])
    chunks = [idxs[i:i + batch_size] for i in range(0, len(idxs), batch_size)]
    if training:
        random.shuffle(chunks)
    for chunk in chunks:
        width = (cached_h[chunk[-1]].shape[0] + 15) // 16 * 16
        bs, d = len(chunk), cached_h[chunk[0]].shape[1]
        h_b = np.zeros((bs, width, d), dtype=np.float16)
        valid = np.zeros((bs, width), dtype=bool)
        pos_b = np.empty(bs, dtype=np.int64)
        for r, i in enumerate(chunk):
            l = cached_h[i].shape[0]
            h_b[r, :l] = cached_h[i]
            valid[r, :l] = True
            pos_b[r] = positions[i]
        yield torch.from_numpy(h_b), torch.from_numpy(valid), torch.from_numpy(pos_b), np.asarray(chunk, dtype=np.int64)


@torch.inference_mode()
def infer_pairs(model, cached_h, positions, indices, amp_dtype) -> np.ndarray:
    model.eval()
    preds = {}
    for h_b, valid, pos_b, idxs in iter_pair_batches(cached_h, positions, indices, training=False, batch_size=128):
        am = (~valid[:, None, None, :]).to(device="cuda", dtype=amp_dtype) * -10000.0
        with torch.autocast("cuda", dtype=amp_dtype):
            logits = model(h_b.to(device="cuda", dtype=amp_dtype), am, pos_b.cuda())
        for i, p in zip(idxs, logits.float().sigmoid().cpu().numpy()):
            preds[int(i)] = float(p)
    return np.array([preds[int(i)] for i in indices], dtype=np.float32)


def iter_deberta_batches(wins, order_indices, pad_id: int, training: bool = False, batch_size: int = 24):
    idxs = sorted(order_indices, key=lambda i: len(wins[i]["ids"]))
    chunks = [idxs[i:i + batch_size] for i in range(0, len(idxs), batch_size)]
    if training:
        random.shuffle(chunks)
    for chunk in chunks:
        width = (len(wins[chunk[-1]]["ids"]) + 15) // 16 * 16
        bs = len(chunk)
        ids = np.full((bs, width), pad_id, dtype=np.int64)
        attn = np.zeros((bs, width), dtype=np.int64)
        max_m = max(len(wins[i]["m"]) for i in chunk)
        rows, starts, ends, cidxs, m_weights, slot_r, slot_c = [], [], [], [], [], [], []
        win_v, win_w = np.empty(bs, dtype=np.int64), np.empty(bs, dtype=np.float32)
        for r, i in enumerate(chunk):
            w = wins[i]
            l = len(w["ids"])
            ids[r, :l] = w["ids"]
            attn[r, :l] = 1
            win_v[r], win_w[r] = w["v"], w["w"]
            for k, (ti, tj, cidx) in enumerate(w["m"]):
                rows.append(r); starts.append(ti); ends.append(tj)
                cidxs.append(cidx); m_weights.append(w["w"]); slot_r.append(r); slot_c.append(k)
        yield (
            torch.from_numpy(ids), torch.from_numpy(attn),
            torch.tensor(rows, dtype=torch.long), torch.tensor(starts, dtype=torch.long),
            torch.tensor(ends, dtype=torch.long), np.asarray(cidxs, dtype=np.int64),
            torch.tensor(m_weights, dtype=torch.float32),
            (bs, max_m, torch.tensor(slot_r, dtype=torch.long), torch.tensor(slot_c, dtype=torch.long),
             torch.from_numpy(win_v), torch.from_numpy(win_w)),
        )


@torch.inference_mode()
def infer_deberta(model, wins, order_indices, n_prices: int, pad_id: int, amp_dtype) -> np.ndarray:
    model.eval()
    result = np.full(n_prices, np.nan, dtype=np.float32)
    for ids, attn, rows, starts, ends, cidxs, _, _ in iter_deberta_batches(wins, order_indices, pad_id, training=False, batch_size=32):
        with torch.autocast("cuda", dtype=amp_dtype):
            logits = model(ids.cuda(), attn.cuda(), rows.cuda(), starts.cuda(), ends.cuda())
        result[cidxs] = logits.float().sigmoid().cpu().numpy()
    return result


# ---------- Level-2: Иерархический Chat-Softmax-with-NONE (28 коэффициентов после объединения весов) ----------

def safe_logit(prob: np.ndarray) -> np.ndarray:
    return logit(np.clip(prob, 1e-5, 1.0 - 1e-5)).astype(np.float32)


def fit_hier_chat_softmax_oof(
    L_tr: np.ndarray,
    y_tr: np.ndarray,
    group_tr: np.ndarray,
    chat_folds: np.ndarray,
    L_ev: np.ndarray,
    v_tr: np.ndarray,
    v_ev: np.ndarray,
    n_chats: int,
    hier_reg: float = 0.05,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Иерархическая per-vertical оптимизация Chat-Softmax-with-NONE NLL на 5-fold OOF."""
    m = L_tr.shape[1]
    by_chat: list[list[int]] = [[] for _ in range(n_chats)]
    for idx, g in enumerate(group_tr):
        by_chat[int(g)].append(idx)
    non_empty = [g for g in range(n_chats) if by_chat[g]]
    max_k = max(len(by_chat[g]) for g in non_empty)
    c_folds = np.array([chat_folds[g] for g in non_empty], dtype=np.int64)
    c_verts = np.array([v_tr[by_chat[g][0]] for g in non_empty], dtype=np.int64)

    L_pad = np.zeros((len(non_empty), max_k, m), dtype=np.float32)
    valid_mask = np.zeros((len(non_empty), max_k), dtype=bool)
    pos_mask = np.zeros((len(non_empty), max_k), dtype=bool)
    for row, g in enumerate(non_empty):
        idxs = by_chat[g]
        L_pad[row, :len(idxs)] = L_tr[idxs]
        valid_mask[row, :len(idxs)] = True
        pos_mask[row, :len(idxs)] = y_tr[idxs] > 0.5

    L_t = torch.from_numpy(L_pad)
    valid_t = torch.from_numpy(valid_mask)
    pos_t = torch.from_numpy(pos_mask)
    has_pos_t = pos_t.any(dim=1)
    verts_t = torch.from_numpy(c_verts)

    n_folds = int(chat_folds.max()) + 1
    oof_z = np.zeros(len(y_tr), dtype=np.float32)
    ev_z = np.zeros(len(L_ev), dtype=np.float32)
    all_wv = []

    for f in range(n_folds):
        torch.manual_seed(SEED + f)
        fit_r = torch.from_numpy(c_folds != f)
        ho_i = chat_folds[group_tr] == f

        raw_w = torch.zeros(m, requires_grad=True)
        delta_w = torch.zeros((N_VERTICALS, m), requires_grad=True)
        raw_sc = torch.zeros(N_VERTICALS, requires_grad=True)
        nb = torch.zeros(N_VERTICALS, requires_grad=True)
        opt = torch.optim.LBFGS([raw_w, delta_w, raw_sc, nb], lr=0.5, max_iter=100, line_search_fn="strong_wolfe")

        Lf, vf, pf, hpf, verf = L_t[fit_r], valid_t[fit_r], pos_t[fit_r], has_pos_t[fit_r], verts_t[fit_r]
        present_vs = [vi for vi in range(N_VERTICALS) if (verf == vi).any()]

        def closure():
            opt.zero_grad()
            W = torch.softmax(raw_w.unsqueeze(0).expand(N_VERTICALS, m) + delta_w, dim=1)
            sc = torch.exp(raw_sc)
            z = sc[verf].unsqueeze(1) * torch.einsum("nkm,nm->nk", Lf, W[verf])
            z_all = torch.where(vf, z, torch.full_like(z, -1e4))
            z_pos = torch.where(pf, z, torch.full_like(z, -1e4))
            nb_row = nb[verf].unsqueeze(1)
            lse_all = torch.logsumexp(torch.cat([nb_row, z_all], dim=1), dim=1)
            target_lse = torch.where(hpf, torch.logsumexp(z_pos, dim=1), nb_row.squeeze(1))
            per_chat = lse_all - target_lse
            loss = sum(per_chat[verf == vi].mean() for vi in present_vs) / len(present_vs)
            loss = loss + 3e-3 * (raw_w ** 2).mean() + 1e-2 * (raw_sc ** 2).mean() + hier_reg * (delta_w ** 2).mean()
            loss.backward()
            return loss

        opt.step(closure)
        with torch.no_grad():
            W_np = torch.softmax(raw_w.unsqueeze(0).expand(N_VERTICALS, m) + delta_w, dim=1).numpy()
            sc_np = torch.exp(raw_sc).numpy()
            nb_np = nb.numpy()
        all_wv.append(W_np)

        vh = v_tr[ho_i]
        oof_z[ho_i] = (sc_np[vh] * np.einsum("nm,nm->n", L_tr[ho_i], W_np[vh]) - nb_np[vh]).astype(np.float32)
        if len(L_ev):
            ev_z += (sc_np[v_ev] * np.einsum("nm,nm->n", L_ev, W_np[v_ev]) - nb_np[v_ev]).astype(np.float32) / n_folds

    return expit(oof_z).astype(np.float32), expit(ev_z).astype(np.float32), np.mean(all_wv, axis=0)

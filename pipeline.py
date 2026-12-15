"""Единый упрощённый пайплайн clean_5 + HierChatSM (prepare / train / eval)."""
from __future__ import annotations

import argparse
import copy
import csv
import gzip
import hashlib
import json
import math
import platform
import random
import shutil
import time
import zipfile
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import StratifiedGroupKFold
from torch import nn

from augmentation import AUG_WEIGHT, build_aug_allow
from compare import compare as paired_compare
from dataset import (
    NONE,
    VERTICALS,
    combined_training_set,
    format_metrics,
    metrics_dict,
    read_data,
    sha256_file,
    submit,
    training_set,
)
from features import Batch, predict_chats
from models import (
    CLEAN_5,
    CROSS_ENC_SPEC,
    DEBERTA_SPEC,
    ROBERTA_SPECS,
    SEED,
    CrossEncoderTop,
    DebertaSpanNet,
    TopBackboneHead,
    build_pairs_aligned,
    cache_bottom_layers,
    cache_pairs,
    chat_softmax_loss,
    encode_masked_corpus,
    encode_pair,
    encode_span_corpus,
    fit_hier_chat_softmax_oof,
    infer_cached,
    infer_deberta,
    infer_pairs,
    iter_cached_batches,
    iter_deberta_batches,
    iter_pair_batches,
    load_tokenizer,
    make_noise_regex,
    safe_logit,
    verify_split_equiv,
)
from tabular import build_tabular_payload, train_hgb_oof

DEFAULT_OUT = Path("artifacts/submit_tv")
TRAIN_OUT = Path("out")
TRAIN_INPUTS = ("tab_data.npz", "rob_384.json.gz", "rob_512.json.gz", "ce_160.json.gz", "deb_384.json.gz")
JOB_CODE = ("dataset.py", "spans.py", "features.py", "augmentation.py", "tabular.py", "models.py", "compare.py", "pipeline.py")


def make_tv_folds(chats, is_val: np.ndarray, seed: int = SEED) -> np.ndarray:
    """5-fold StratifiedGroupKFold со стратификацией по вертикали, наличию цены и источнику."""
    strat = [f"{c.vertical}:{int(c.target != NONE)}:{int(iv)}" for c, iv in zip(chats, is_val, strict=True)]
    chat_ids = [c.id for c in chats]
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    folds = np.full(len(chats), -1, dtype=np.int32)
    for fold, (_, hold_idx) in enumerate(splitter.split(chat_ids, strat, chat_ids)):
        folds[hold_idx] = fold
    if (folds < 0).any():
        raise ValueError("Не все чаты распределены по фолдам")
    return folds


def _write_gz_json(path: Path, payload: dict) -> str:
    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    path.write_bytes(gzip.compress(raw, compresslevel=5, mtime=0))
    return sha256_file(path)


def candidate_sha(batch: Batch) -> str:
    pairs = [(int(g), item.price) for g, item in zip(batch.group, batch.items, strict=True)]
    return hashlib.sha256(json.dumps(pairs).encode("utf-8")).hexdigest()


def _pack_job(zip_path: Path, inputs: tuple[Path, ...]) -> dict[str, str]:
    """Фиксированная дата ZIP и код из каталога скрипта, независимо от cwd."""
    code = [Path(__file__).with_name(name) for name in JOB_CODE]
    with zipfile.ZipFile(zip_path, "w") as archive:
        for path in (*inputs, *code):
            entry = zipfile.ZipInfo(path.name)
            entry.compress_type = zipfile.ZIP_DEFLATED
            with path.open("rb") as src, archive.open(entry, "w") as dst:
                shutil.copyfileobj(src, dst)
    return {path.name: sha256_file(path) for path in code}


def _build_fullchat_payload(
    tag: str, spec: dict, encoder_fn, chats, chat_folds: np.ndarray,
    test_chats, test_msgs: set, b_tv: Batch, b_te: Batch,
) -> dict:
    all_chats, _, all_folds, is_orig, allow_masks = build_aug_allow(
        chats, chat_folds, seed=SEED + spec["seed_offset"], blocked_msgs=test_msgs
    )
    weights = [
        (1.0 if i < len(chats) else AUG_WEIGHT) * (spec["service_boost"] if c.vertical == "Services" else 1.0)
        for i, c in enumerate(all_chats)
    ]
    tok = load_tokenizer(spec)
    tr_wins, tr_prices, tr_groups = encoder_fn(all_chats, tok, spec["limit"], weights, all_folds, is_orig, allow_masks)
    te_wins, te_prices, _ = encoder_fn(test_chats, tok, spec["limit"])

    orig_mask = [g < len(chats) for g in tr_groups]
    if [p for p, m in zip(tr_prices, orig_mask) if m] != [it.price for it in b_tv.items]:
        raise ValueError(f"[{tag}] Порядок кандидатов train+val не совпадает с Batch")
    if te_prices != [it.price for it in b_te.items]:
        raise ValueError(f"[{tag}] Порядок кандидатов test не совпадает с Batch")

    orig_cands = [idx for idx, m in enumerate(orig_mask) if m]
    return {
        "tag": tag, "spec": spec, "pad_id": int(tok.pad_token_id),
        "n_tr_all": len(tr_prices), "n_tr_orig": len(b_tv.items), "n_te": len(b_te.items),
        "orig_cands": orig_cands,
        "orig_cand_folds": [int(chat_folds[tr_groups[idx]]) for idx in orig_cands],
        "y_all": [int(all_chats[g].target == p) for g, p in zip(tr_groups, tr_prices)],
        "tr_wins": tr_wins, "te_wins": te_wins,
    }


def _build_cross_enc_payload(chats, chat_folds: np.ndarray, test_chats, b_tv: Batch, b_te: Batch) -> dict:
    tok = load_tokenizer(CROSS_ENC_SPEC)
    noise_re = make_noise_regex(tok.mask_token)
    tv_pairs = build_pairs_aligned(chats, noise_re)
    te_pairs = build_pairs_aligned(test_chats, noise_re)
    if [x[2] for x in tv_pairs] != [it.price for it in b_tv.items]:
        raise ValueError("[cross_enc_roberta] Порядок кандидатов train+val не совпадает с Batch")
    if [x[2] for x in te_pairs] != [it.price for it in b_te.items]:
        raise ValueError("[cross_enc_roberta] Порядок кандидатов test не совпадает с Batch")
    return {
        "spec": CROSS_ENC_SPEC, "pad_id": int(tok.pad_token_id),
        "n_tr": len(b_tv.items), "n_te": len(b_te.items),
        "y_all": b_tv.y.astype(int).tolist(),
        "fold_all": chat_folds[b_tv.group].astype(int).tolist(),
        "serv_tr": [int(chats[g].vertical == "Services") for g in b_tv.group],
        "serv_te": [int(test_chats[g].vertical == "Services") for g in b_te.group],
        "tr_enc": [encode_pair(it, tok, CROSS_ENC_SPEC["length"]) for it in tv_pairs],
        "te_enc": [encode_pair(it, tok, CROSS_ENC_SPEC["length"]) for it in te_pairs],
    }


def _split_data(data: Path, validation: bool):
    train, val = read_data(data, "train"), read_data(data, "val")
    if validation:
        fit = training_set(train, val)
        return fit, np.zeros(len(fit), dtype=np.int8), val
    fit, is_val = combined_training_set(train, val)
    test = read_data(data, "test")
    if ({c.id for c in fit} & {c.id for c in test}
            or {c.messages for c in fit} & {c.messages for c in test}):
        raise ValueError("Пересечение обучения с test по идентификатору или тексту")
    return fit, is_val, test


def _versions():
    packages = ("numpy", "scipy", "scikit-learn", "torch", "transformers")
    return {"python": platform.python_version(), **{p: version(p) for p in packages}}


def cmd_prepare(data: Path, out: Path, validation: bool = False):
    out.mkdir(parents=True, exist_ok=True)
    trainval, is_val, held = _split_data(data, validation)
    test_chats = [replace(c, target=None) for c in held]
    chat_folds = make_tv_folds(trainval, is_val, seed=SEED)
    test_msgs = {c.messages for c in test_chats}
    b_tv, b_te = Batch(trainval), Batch(test_chats)

    print(
        f"fit={len(trainval)} (train={int((is_val == 0).sum())}, val={int((is_val == 1).sum())}), "
        f"tv_cands={len(b_tv.items)} (pos={int(b_tv.y.sum())}), predict={len(test_chats)}, te_cands={len(b_te.items)}",
        flush=True,
    )
    np.save(out / "chat_folds.npy", chat_folds)
    np.save(out / "is_val.npy", is_val)

    tab_path = out / "tab_data.npz"
    np.savez_compressed(tab_path, **build_tabular_payload(trainval, chat_folds, test_chats, test_msgs))
    rob384_path = out / "rob_384.json.gz"
    rob384_sha = _write_gz_json(
        rob384_path, _build_fullchat_payload("ruroberta_large", ROBERTA_SPECS["ruroberta_large"], encode_masked_corpus, trainval, chat_folds, test_chats, test_msgs, b_tv, b_te)
    )
    rob512_path = out / "rob_512.json.gz"
    rob512_sha = _write_gz_json(
        rob512_path, _build_fullchat_payload("ruroberta_large_deep", ROBERTA_SPECS["ruroberta_large_deep"], encode_masked_corpus, trainval, chat_folds, test_chats, test_msgs, b_tv, b_te)
    )
    ce_path = out / "ce_160.json.gz"
    ce_sha = _write_gz_json(ce_path, _build_cross_enc_payload(trainval, chat_folds, test_chats, b_tv, b_te))
    deb_path = out / "deb_384.json.gz"
    deb_sha = _write_gz_json(
        deb_path, _build_fullchat_payload(DEBERTA_SPEC["tag"], DEBERTA_SPEC, encode_span_corpus, trainval, chat_folds, test_chats, test_msgs, b_tv, b_te)
    )

    zip_path = out / "job.zip"
    code_sha = _pack_job(zip_path, (tab_path, rob384_path, rob512_path, ce_path, deb_path))

    manifest = {
        "seed": SEED, "versions": _versions(), "prediction_split": "val" if validation else "test",
        "code_sha": code_sha,
        "candidates_sha": {"oof": candidate_sha(b_tv), "test": candidate_sha(b_te)},
        "revisions": {s["hf_repo"]: s["revision"] for s in (*ROBERTA_SPECS.values(), CROSS_ENC_SPEC, DEBERTA_SPEC)},
        "n_trainval_chats": len(trainval), "n_train_chats": int((is_val == 0).sum()),
        "n_val_chats": int((is_val == 1).sum()), "n_test_chats": len(test_chats),
        "n_tv_cands": len(b_tv.items), "n_tv_pos": int(b_tv.y.sum()), "n_te_cands": len(b_te.items),
        "csv_sha": {s: sha256_file(data / f"{s}.csv") for s in
                    (("train", "val") if validation else ("train", "val", "test"))},
        "files_sha": {
            "chat_folds.npy": sha256_file(out / "chat_folds.npy"),
            "is_val.npy": sha256_file(out / "is_val.npy"),
            "tab_data.npz": sha256_file(tab_path),
            "rob_384.json.gz": rob384_sha, "rob_512.json.gz": rob512_sha,
            "ce_160.json.gz": ce_sha, "deb_384.json.gz": deb_sha,
            "job.zip": sha256_file(zip_path),
        },
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    print(f"DONE {zip_path} ({zip_path.stat().st_size / 1e6:.2f} MB) sha256={manifest['files_sha']['job.zip']}", flush=True)


# ---------- Обучение (GPU/Colab) ----------

def _opt_step(loss: torch.Tensor, model: nn.Module, opt, sched, scaler, use_bf16: bool):
    if use_bf16:
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
    else:
        scale_before = scaler.get_scale()
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        if scaler.get_scale() >= scale_before:
            sched.step()


def _seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _load_backbone(hf_repo: str, revision: str):
    from transformers import AutoModel
    try:
        return AutoModel.from_pretrained(hf_repo, revision=revision, add_pooling_layer=False, attn_implementation="sdpa")
    except TypeError:
        return AutoModel.from_pretrained(hf_repo, revision=revision)


def _train_masked(json_gz: str, tag: str, meta: dict):
    from transformers import get_cosine_schedule_with_warmup

    if (TRAIN_OUT / f"oof_{tag}_last.npy").exists() and (TRAIN_OUT / f"test_{tag}_last.npy").exists():
        print(f"[{tag}] Уже готово, пропуск", flush=True)
        return
    if not torch.cuda.is_available():
        raise RuntimeError("Нужен CUDA GPU")
    t0 = time.monotonic()
    with gzip.open(json_gz, "rt", encoding="utf-8") as f:
        data = json.load(f)

    spec, pad_id = data["spec"], int(data["pad_id"])
    tr_wins, te_wins = data["tr_wins"], data["te_wins"]
    y_all = np.asarray(data["y_all"], dtype=np.float32)
    orig_cands = np.asarray(data["orig_cands"], dtype=np.int64)
    orig_cand_folds = np.asarray(data["orig_cand_folds"], dtype=np.int32)
    use_bf16 = torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16

    base_model = _load_backbone(spec["hf_repo"], spec["revision"])
    frozen = int(spec["frozen_layers"])
    verify_split_equiv(base_model, frozen, pad_id=pad_id)
    hidden = base_model.config.hidden_size
    top_layers = copy.deepcopy(base_model.encoder.layer[frozen:]).cpu()
    tr_cached = cache_bottom_layers(base_model, tr_wins, frozen, pad_id, amp_dtype, bs=64)
    te_cached = cache_bottom_layers(base_model, te_wins, frozen, pad_id, amp_dtype, bs=64)
    del base_model
    torch.cuda.empty_cache()

    oof = np.full(int(data["n_tr_orig"]), np.nan, dtype=np.float32)
    test = np.zeros(int(data["n_te"]), dtype=np.float32)
    epochs, bs, base_lr, llrd = int(spec["epochs"]), int(spec["batch"]), float(spec["lr"]), float(spec.get("llrd", 0.88))
    te_all = list(range(len(te_wins)))

    for fold in range(5):
        tf = time.monotonic()
        _seed_all(SEED + int(spec["seed_offset"]) + fold * 29)
        fit_wins = [i for i, w in enumerate(tr_wins) if (w["a"] & (1 << fold)) != 0]
        ho_wins = [i for i, w in enumerate(tr_wins) if w["f"] == fold and w["o"] == 1]

        model = TopBackboneHead(top_layers, hidden, msd=bool(spec.get("msd", False))).cuda()
        groups = [{"params": model.head_parameters(), "lr": 4e-4}]
        for li, lyr in enumerate(model.layers):
            groups.append({"params": lyr.parameters(), "lr": base_lr * (llrd ** (len(model.layers) - 1 - li))})
        opt = torch.optim.AdamW(groups, weight_decay=0.01)
        steps = epochs * math.ceil(len(fit_wins) / bs)
        sched = get_cosine_schedule_with_warmup(opt, max(1, steps // 10), steps)
        scaler = torch.amp.GradScaler("cuda", enabled=not use_bf16)

        for ep in range(1, epochs + 1):
            model.train()
            tot, n_st = 0.0, 0
            for h_b, valid, rows, cols, cidxs, mw, chat_meta in iter_cached_batches(tr_wins, tr_cached, fit_wins, True, bs):
                opt.zero_grad(set_to_none=True)
                am = (~valid[:, None, None, :]).to(device="cuda", dtype=amp_dtype) * -10000.0
                with torch.autocast("cuda", dtype=amp_dtype):
                    logits = model(h_b.to(device="cuda", dtype=amp_dtype), am, rows.cuda(), cols.cuda())
                loss = chat_softmax_loss(logits, torch.from_numpy(y_all[cidxs]).cuda(), mw.cuda(), model.none_bias, chat_meta)
                _opt_step(loss, model, opt, sched, scaler, use_bf16)
                tot += float(loss.item()); n_st += 1
            print(f"  [{tag} f={fold} ep={ep}/{epochs}] loss={tot/n_st:.4f} t={time.monotonic()-tf:.0f}s", flush=True)

        ho_mask = orig_cand_folds == fold
        ho_p = infer_cached(model, tr_wins, tr_cached, ho_wins, int(data["n_tr_all"]), amp_dtype)[orig_cands[ho_mask]]
        te_p = infer_cached(model, te_wins, te_cached, te_all, int(data["n_te"]), amp_dtype)
        if not (np.isfinite(ho_p).all() and np.isfinite(te_p).all()):
            raise RuntimeError(f"[{tag}] NaN в прогнозах")
        oof[ho_mask] = ho_p
        test += te_p / 5.0
        del model, opt, sched
        torch.cuda.empty_cache()

    np.save(TRAIN_OUT / f"oof_{tag}_last.npy", oof)
    np.save(TRAIN_OUT / f"test_{tag}_last.npy", test)
    meta["stages"][tag] = {"elapsed_sec": round(time.monotonic() - t0, 1)}


def _train_cross_enc(meta: dict):
    from transformers import get_cosine_schedule_with_warmup

    tag = "cross_enc_roberta"
    if (TRAIN_OUT / f"oof_{tag}_last.npy").exists() and (TRAIN_OUT / f"test_{tag}_last.npy").exists():
        print(f"[{tag}] Уже готово, пропуск", flush=True)
        return
    if not torch.cuda.is_available():
        raise RuntimeError("Нужен CUDA GPU")
    t0 = time.monotonic()
    with gzip.open("ce_160.json.gz", "rt", encoding="utf-8") as f:
        data = json.load(f)

    spec, pad_id = data["spec"], int(data["pad_id"])
    y_all = np.asarray(data["y_all"], dtype=np.float32)
    fold_all = np.asarray(data["fold_all"], dtype=np.int32)
    serv_tr, serv_te = np.asarray(data["serv_tr"], dtype=bool), np.asarray(data["serv_te"], dtype=bool)

    score_tr = np.maximum(np.load(TRAIN_OUT / "oof_hgb.npy"), np.load(TRAIN_OUT / "oof_ruroberta_large_last.npy"))
    score_te = np.maximum(np.load(TRAIN_OUT / "test_hgb.npy"), np.load(TRAIN_OUT / "test_ruroberta_large_last.npy"))
    keep_tr = np.flatnonzero((score_tr >= 0.015) | ((score_tr >= 0.005) & serv_tr))
    keep_te = np.flatnonzero((score_te >= 0.015) | ((score_te >= 0.005) & serv_te))

    tr_enc = [data["tr_enc"][i] for i in keep_tr]
    te_enc = [data["te_enc"][i] for i in keep_te]
    y_keep, fold_keep = y_all[keep_tr], fold_all[keep_tr]
    w_keep = np.where(serv_tr[keep_tr], float(spec["service_boost"]), 1.0).astype(np.float32)

    use_bf16 = torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    base_model = _load_backbone(spec["hf_repo"], spec["revision"])
    frozen = int(spec["frozen_layers"])
    verify_split_equiv(base_model, frozen, pad_id=pad_id)
    hidden = base_model.config.hidden_size
    top_layers = copy.deepcopy(base_model.encoder.layer[frozen:]).cpu()
    tr_cached, tr_pos = cache_pairs(base_model, tr_enc, frozen, pad_id, amp_dtype, bs=128)
    te_cached, te_pos = cache_pairs(base_model, te_enc, frozen, pad_id, amp_dtype, bs=128)
    del base_model
    torch.cuda.empty_cache()

    oof = np.full(int(data["n_tr"]), 0.001, dtype=np.float32)
    te_keep = np.zeros(len(keep_te), dtype=np.float32)
    epochs, bs, base_lr = int(spec["epochs"]), int(spec["batch"]), float(spec["lr"])
    te_all = list(range(len(keep_te)))

    for fold in range(5):
        tf = time.monotonic()
        _seed_all(SEED + int(spec["seed_offset"]) + fold * 23)
        fit_i = np.flatnonzero(fold_keep != fold).tolist()
        ho_i = np.flatnonzero(fold_keep == fold).tolist()

        model = CrossEncoderTop(top_layers, hidden).cuda()
        groups = [{"params": list(model.head.parameters()), "lr": 4e-4}]
        for li, lyr in enumerate(model.layers):
            groups.append({"params": lyr.parameters(), "lr": base_lr * (0.88 ** (len(model.layers) - 1 - li))})
        opt = torch.optim.AdamW(groups, weight_decay=0.01)
        steps = epochs * math.ceil(len(fit_i) / bs)
        sched = get_cosine_schedule_with_warmup(opt, max(1, steps // 10), steps)
        scaler = torch.amp.GradScaler("cuda", enabled=not use_bf16)

        for ep in range(1, epochs + 1):
            model.train()
            tot, n_st = 0.0, 0
            for h_b, valid, pos_b, idxs in iter_pair_batches(tr_cached, tr_pos, fit_i, True, bs):
                opt.zero_grad(set_to_none=True)
                am = (~valid[:, None, None, :]).to(device="cuda", dtype=amp_dtype) * -10000.0
                mw = torch.from_numpy(w_keep[idxs]).cuda()
                with torch.autocast("cuda", dtype=amp_dtype):
                    logits = model(h_b.to(device="cuda", dtype=amp_dtype), am, pos_b.cuda())
                loss = (nn.functional.binary_cross_entropy_with_logits(logits.float(), torch.from_numpy(y_keep[idxs]).cuda(), reduction="none") * mw).sum() / mw.sum().clamp_min(1.0)
                _opt_step(loss, model, opt, sched, scaler, use_bf16)
                tot += float(loss.item()); n_st += 1
            print(f"  [{tag} f={fold} ep={ep}/{epochs}] loss={tot/n_st:.4f} t={time.monotonic()-tf:.0f}s", flush=True)

        oof[keep_tr[ho_i]] = infer_pairs(model, tr_cached, tr_pos, ho_i, amp_dtype)
        te_keep += infer_pairs(model, te_cached, te_pos, te_all, amp_dtype) / 5.0
        del model, opt, sched
        torch.cuda.empty_cache()

    test = np.full(int(data["n_te"]), 0.001, dtype=np.float32)
    test[keep_te] = te_keep
    np.save(TRAIN_OUT / f"oof_{tag}_last.npy", oof)
    np.save(TRAIN_OUT / f"test_{tag}_last.npy", test)
    meta["stages"][tag] = {"elapsed_sec": round(time.monotonic() - t0, 1), "keep_tr": int(len(keep_tr)), "keep_te": int(len(keep_te))}


def _train_deberta(meta: dict):
    from transformers import AutoModel, get_cosine_schedule_with_warmup

    tag = "mdeberta_v3_nli"
    if (TRAIN_OUT / f"oof_{tag}_last.npy").exists() and (TRAIN_OUT / f"test_{tag}_last.npy").exists():
        print(f"[{tag}] Уже готово, пропуск", flush=True)
        return
    if not torch.cuda.is_available():
        raise RuntimeError("Нужен CUDA GPU")
    t0 = time.monotonic()
    with gzip.open("deb_384.json.gz", "rt", encoding="utf-8") as f:
        data = json.load(f)

    spec, pad_id = data["spec"], int(data["pad_id"])
    tr_wins, te_wins = data["tr_wins"], data["te_wins"]
    y_all = np.asarray(data["y_all"], dtype=np.float32)
    orig_cands = np.asarray(data["orig_cands"], dtype=np.int64)
    orig_cand_folds = np.asarray(data["orig_cand_folds"], dtype=np.int32)
    use_bf16 = torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    base_encoder = AutoModel.from_pretrained(spec["hf_repo"], revision=spec["revision"]).cpu()

    oof = np.full(int(data["n_tr_orig"]), np.nan, dtype=np.float32)
    test = np.zeros(int(data["n_te"]), dtype=np.float32)
    epochs, bs, frozen = int(spec["epochs"]), int(spec["batch"]), int(spec["frozen_layers"])
    base_lr, llrd = float(spec["lr"]), float(spec.get("llrd", 0.92))
    te_all = list(range(len(te_wins)))

    for fold in range(5):
        tf = time.monotonic()
        _seed_all(SEED + int(spec["seed_offset"]) + fold * 29)
        fit_wins = [i for i, w in enumerate(tr_wins) if (w["a"] & (1 << fold)) != 0]
        ho_wins = [i for i, w in enumerate(tr_wins) if w["f"] == fold and w["o"] == 1]

        model = DebertaSpanNet(base_encoder, frozen_layers=frozen).cuda()
        groups = [{"params": [p for n, p in model.named_parameters() if not n.startswith("encoder.") and p.requires_grad], "lr": 4e-4}]
        other_enc = [p for n, p in model.encoder.named_parameters() if p.requires_grad and not n.startswith("encoder.layer.")]
        if other_enc:
            groups.append({"params": other_enc, "lr": base_lr})
        n_layers = len(model.encoder.encoder.layer)
        for li, lyr in enumerate(model.encoder.encoder.layer):
            tr_p = [p for p in lyr.parameters() if p.requires_grad]
            if tr_p:
                groups.append({"params": tr_p, "lr": base_lr * (llrd ** (n_layers - 1 - li))})
        opt = torch.optim.AdamW(groups, weight_decay=0.01)
        steps = epochs * math.ceil(len(fit_wins) / bs)
        sched = get_cosine_schedule_with_warmup(opt, max(1, steps // 10), steps)
        scaler = torch.amp.GradScaler("cuda", enabled=not use_bf16)

        for ep in range(1, epochs + 1):
            model.train()
            tot, n_st = 0.0, 0
            for ids, attn, rows, starts, ends, cidxs, mw, chat_meta in iter_deberta_batches(tr_wins, fit_wins, pad_id, True, bs):
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=amp_dtype):
                    logits = model(ids.cuda(), attn.cuda(), rows.cuda(), starts.cuda(), ends.cuda())
                loss = chat_softmax_loss(logits, torch.from_numpy(y_all[cidxs]).cuda(), mw.cuda(), model.none_bias, chat_meta)
                _opt_step(loss, model, opt, sched, scaler, use_bf16)
                tot += float(loss.item()); n_st += 1
            print(f"  [{tag} f={fold} ep={ep}/{epochs}] loss={tot/n_st:.4f} t={time.monotonic()-tf:.0f}s", flush=True)

        ho_mask = orig_cand_folds == fold
        ho_p = infer_deberta(model, tr_wins, ho_wins, int(data["n_tr_all"]), pad_id, amp_dtype)[orig_cands[ho_mask]]
        te_p = infer_deberta(model, te_wins, te_all, int(data["n_te"]), pad_id, amp_dtype)
        if not (np.isfinite(ho_p).all() and np.isfinite(te_p).all()):
            raise RuntimeError(f"[{tag}] NaN в прогнозах")
        oof[ho_mask] = ho_p
        test += te_p / 5.0
        del model, opt, sched
        torch.cuda.empty_cache()

    np.save(TRAIN_OUT / f"oof_{tag}_last.npy", oof)
    np.save(TRAIN_OUT / f"test_{tag}_last.npy", test)
    meta["stages"][tag] = {"elapsed_sec": round(time.monotonic() - t0, 1)}


def _train_l2(meta: dict):
    t0 = time.monotonic()
    d = np.load("tab_data.npz")
    P_tv = np.column_stack([
        np.load(TRAIN_OUT / "oof_ruroberta_large_last.npy"),
        np.load(TRAIN_OUT / "oof_ruroberta_large_deep_last.npy"),
        np.load(TRAIN_OUT / "oof_cross_enc_roberta_last.npy"),
        np.load(TRAIN_OUT / "oof_mdeberta_v3_nli_last.npy"),
        np.load(TRAIN_OUT / "oof_hgb.npy"),
    ]).astype(np.float32)
    P_te = np.column_stack([
        np.load(TRAIN_OUT / "test_ruroberta_large_last.npy"),
        np.load(TRAIN_OUT / "test_ruroberta_large_deep_last.npy"),
        np.load(TRAIN_OUT / "test_cross_enc_roberta_last.npy"),
        np.load(TRAIN_OUT / "test_mdeberta_v3_nli_last.npy"),
        np.load(TRAIN_OUT / "test_hgb.npy"),
    ]).astype(np.float32)
    cs_o, cs_t, w = fit_hier_chat_softmax_oof(
        safe_logit(P_tv), d["y_tv"], d["group_tv"], d["chat_folds"],
        safe_logit(P_te), d["v_tv"], d["v_te"], int(d["n_tv_chats"]), hier_reg=0.05,
    )
    np.save(TRAIN_OUT / "chatsm_clean_5_last_oof.npy", cs_o)
    np.save(TRAIN_OUT / "chatsm_clean_5_last_test.npy", cs_t)
    w_dict = {m: round(float(val), 4) for m, val in zip(CLEAN_5, w.mean(axis=0))}
    meta["stages"]["l2"] = {"elapsed_sec": round(time.monotonic() - t0, 1), "chatsm_weights": w_dict}
    print(f"[l2 chatsm] DONE in {time.monotonic() - t0:.1f}s weights={w_dict}", flush=True)


def _training_meta():
    """Возобновлять обучение можно только с прежним кодом, данными и зависимостями."""
    TRAIN_OUT.mkdir(exist_ok=True)
    meta_path = TRAIN_OUT / "meta.json"
    run = {
        "inputs_sha": {name: sha256_file(Path(name)) for name in TRAIN_INPUTS},
        "code_sha": {name: sha256_file(Path(__file__).with_name(name)) for name in JOB_CODE},
        "versions": _versions(), "seed": SEED,
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
        "cuda": torch.version.cuda,
    }
    if meta_path.exists():
        cached = json.loads(meta_path.read_text())
        if any(cached.get(k) != v for k, v in run.items()):
            raise ValueError("Кэш out/ от другого запуска. Распакуйте job.zip в новый каталог.")
        return cached
    if any(TRAIN_OUT.glob("*.npy")):
        raise ValueError("Нет метаданных для кэша out/. Используйте новый каталог.")
    meta = {**run, "stages": {}}
    meta_path.write_text(json.dumps(meta, indent=2))
    return meta


def cmd_train(stage: str):
    meta = _training_meta()
    meta_path = TRAIN_OUT / "meta.json"
    if stage in ("all", "hgb"):
        if not ((TRAIN_OUT / "oof_hgb.npy").exists() and (TRAIN_OUT / "test_hgb.npy").exists()):
            t0 = time.monotonic()
            oof_hgb, test_hgb = train_hgb_oof("tab_data.npz")
            np.save(TRAIN_OUT / "oof_hgb.npy", oof_hgb)
            np.save(TRAIN_OUT / "test_hgb.npy", test_hgb)
            meta["stages"]["hgb"] = {"elapsed_sec": round(time.monotonic() - t0, 1)}
    if stage in ("all", "ruroberta_large"):
        _train_masked("rob_384.json.gz", "ruroberta_large", meta)
    if stage in ("all", "cross_enc_roberta"):
        _train_cross_enc(meta)
    if stage in ("all", "ruroberta_large_deep"):
        _train_masked("rob_512.json.gz", "ruroberta_large_deep", meta)
    if stage in ("all", "mdeberta_v3_nli"):
        _train_deberta(meta)
    if stage in ("all", "l2"):
        _train_l2(meta)

    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    tmp = Path("results.zip.tmp")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(TRAIN_OUT.iterdir()):
            z.write(p, p.name)
    tmp.replace("results.zip")
    print("PACKED results.zip", flush=True)


# ---------- Локальная оценка и генерация answer.csv ----------

def _load_results_zip(results_zip: Path, manifest: dict) -> dict[str, np.ndarray]:
    arrays: dict[str, np.ndarray] = {}
    with zipfile.ZipFile(results_zip) as z:
        meta = json.loads(z.read("meta.json"))
        for name in TRAIN_INPUTS:
            if meta.get("inputs_sha", {}).get(name) != manifest["files_sha"][name]:
                raise ValueError(f"results.zip не соответствует manifest.json для {name}")
        if "code_sha" in manifest and meta.get("code_sha") != manifest["code_sha"]:
            raise ValueError("Код обучения в results.zip не соответствует manifest.json")
        for name in z.namelist():
            if name.endswith(".npy"):
                with z.open(name) as f:
                    arrays[name[:-4]] = np.load(f, allow_pickle=False)
    return arrays


def _prediction_matrix(arrays, split, size):
    columns = []
    for model in CLEAN_5:
        key = f"{split}_{model}" + ("" if model == "hgb" else "_last")
        if key not in arrays:
            raise ValueError(f"В results.zip нет {key}. Завершите обучение всех моделей.")
        values = arrays[key]
        if (values.shape != (size,) or not np.isfinite(values).all()
                or np.any((values < 0) | (values > 1))):
            raise ValueError(f"Ожидалось {size} вероятностей от 0 до 1 в {key}")
        columns.append(values)
    return np.column_stack(columns).astype(np.float32)


def _check_inputs(data, out, manifest, validation):
    for split in (("train", "val") if validation else ("train", "val", "test")):
        if sha256_file(data / f"{split}.csv") != manifest["csv_sha"][split]:
            raise ValueError(f"Изменился {split}.csv. Используйте данные исходного запуска.")
    if sha256_file(out / "chat_folds.npy") != manifest["files_sha"]["chat_folds.npy"]:
        raise ValueError("Изменилось разбиение chat_folds.npy")


def _csv_stats(path_new: Path, path_old: Path | None, test_chats) -> dict:
    def read_map(p: Path) -> dict[str, str]:
        with p.open(encoding="utf-8", newline="") as f:
            r = csv.reader(f)
            next(r)
            return {k: v for k, v in r}

    new_m = read_map(path_new)
    by_v = {v: [0, 0] for v in VERTICALS}
    for c in test_chats:
        by_v[c.vertical][0] += 1
        by_v[c.vertical][1] += int(new_m[c.id] != NONE)
    stats = {
        "total": len(test_chats),
        "predicted_prices": sum(v[1] for v in by_v.values()),
        "predicted_none": sum(v[0] - v[1] for v in by_v.values()),
        "by_vertical": {v: {"total": t, "prices": p, "rate": round(p / t, 4)} for v, (t, p) in by_v.items()},
    }
    if path_old is not None and path_old.exists():
        old_m = read_map(path_old)
        diff = sum(1 for c in test_chats if new_m[c.id] != old_m[c.id])
        stats["diff_vs_prev"] = diff
        stats["diff_vs_prev_pct"] = round(100.0 * diff / len(test_chats), 2)
    return stats


def cmd_eval(data: Path, out: Path, results_zip: Path, submit_path: Path | None, holdout_npz: Path | None):
    manifest = json.loads((out / "manifest.json").read_text())
    validation = manifest.get("prediction_split", "test") == "val"
    if validation and (submit_path or holdout_npz):
        raise ValueError("В режиме val результат сохраняется в val_predictions.csv. Уберите --submit и --holdout.")
    if submit_path and submit_path.resolve() in {(data / f"{s}.csv").resolve() for s in ("train", "val", "test")}:
        raise ValueError("Нельзя перезаписать исходный CSV")
    _check_inputs(data, out, manifest, validation)
    arrays = _load_results_zip(results_zip, manifest)
    if "candidates_sha" not in manifest:
        print("Архив прежней версии. Проверены CSV и фолды, контрольной суммы кандидатов нет.")
    trainval, is_val, test_chats = _split_data(data, validation)
    chat_folds = np.load(out / "chat_folds.npy")
    b_tv, b_te = Batch(trainval), Batch(test_chats)
    if chat_folds.shape != (len(trainval),) or set(chat_folds.tolist()) != set(range(5)):
        raise ValueError("Ожидалось пять фолдов для всех чатов обучения")
    if "candidates_sha" in manifest and manifest["candidates_sha"] != {
        "oof": candidate_sha(b_tv), "test": candidate_sha(b_te)
    }:
        raise ValueError("Изменились кандидаты или их порядок")

    v_map = {v: i for i, v in enumerate(VERTICALS)}
    v_tv = np.array([v_map[trainval[g].vertical] for g in b_tv.group], dtype=np.int64)
    v_te = np.array([v_map[test_chats[g].vertical] for g in b_te.group], dtype=np.int64)

    P_tv = _prediction_matrix(arrays, "oof", len(b_tv.items))
    P_te = _prediction_matrix(arrays, "test", len(b_te.items))
    print(f"\n=== LEVEL-1 OOF ({len(trainval)} чатов, th=0.50) ===", flush=True)
    l1_report = {}
    for m, po in zip(CLEAN_5, P_tv.T, strict=True):
        preds = predict_chats(b_tv, po, threshold=0.50)
        l1_report[m] = metrics_dict(trainval, preds)
        macro, parts = format_metrics(trainval, preds)
        print(f"  {m:24s} | OOF={macro:.6f} ({parts})", flush=True)

    cs_o, cs_t, w_h = fit_hier_chat_softmax_oof(
        safe_logit(P_tv), b_tv.y.astype(np.float32), b_tv.group, chat_folds,
        safe_logit(P_te), v_tv, v_te, len(trainval), hier_reg=0.05,
    )

    oof_preds = predict_chats(b_tv, cs_o, threshold=0.50)
    macro_all, parts_all = format_metrics(trainval, oof_preds)
    m_all = metrics_dict(trainval, oof_preds)
    m_tr = metrics_dict([c for c, iv in zip(trainval, is_val) if iv == 0], [p for p, iv in zip(oof_preds, is_val) if iv == 0])
    m_va = None if validation else metrics_dict([c for c, iv in zip(trainval, is_val) if iv == 1], [p for p, iv in zip(oof_preds, is_val) if iv == 1])
    w_dict = {m: round(float(val), 4) for m, val in zip(CLEAN_5, w_h.mean(axis=0))}

    print("\n=== LEVEL-2: HierChatSM (th=0.50) ===", flush=True)
    print(f"  OOF({len(trainval)}) = {macro_all:.6f} ({parts_all})", flush=True)
    if m_va:
        print(f"  train_slice = {m_tr['macro']:.6f} | val_slice = {m_va['macro']:.6f}", flush=True)
    print(f"  mean weights = {w_dict}", flush=True)

    # Проверка парным бутстрепом против прежнего blend50 (если есть s2_clean_5_last_oof в архиве)
    cmp_vs_blend50 = None
    if "s2_clean_5_last_oof" in arrays and "chatsm_clean_5_last_oof" in arrays:
        from scipy.special import expit
        prev_o = expit(0.5 * safe_logit(arrays["chatsm_clean_5_last_oof"]) + 0.5 * safe_logit(arrays["s2_clean_5_last_oof"]))
        prev_preds = predict_chats(b_tv, prev_o, threshold=0.50)
        cmp = paired_compare(trainval, prev_preds, oof_preds)
        old_m, new_m, delta, lo, hi = cmp["macro"]
        cmp_vs_blend50 = {"prev": old_m, "simple": new_m, "delta": delta, "ci95": [lo, hi]}
        print(f"  vs blend50(75 L2 + cb_rank): {old_m:.6f} -> {new_m:.6f} ({delta:+.6f}), 95% CI [{lo:+.6f}, {hi:+.6f}]", flush=True)

    # Опциональная проверка на строгом разбиении train (19 839) -> val (3 621)
    holdout_report = None
    if holdout_npz is not None:
        raw_train, raw_val = read_data(data, "train"), read_data(data, "val")
        hd = np.load(holdout_npz, allow_pickle=False)
        h_names = [str(x) for x in hd["names"]]
        cols = [h_names.index(m) for m in CLEAN_5]
        tr_only = training_set(raw_train, raw_val)
        b_tr_only, b_va_only = Batch(tr_only), Batch(raw_val)
        if not (np.array_equal(hd["group_tr"], b_tr_only.group)
                and np.array_equal(hd["group_va"], b_va_only.group)
                and np.array_equal(hd["y_tr"], b_tr_only.y)):
            raise ValueError("Кандидаты --holdout не совпадают с текущими данными")
        ho_o, ho_v, _ = fit_hier_chat_softmax_oof(
            safe_logit(hd["P_tr"][:, cols]), hd["y_tr"], hd["group_tr"], hd["chat_folds"],
            safe_logit(hd["P_va"][:, cols]), hd["v_tr"], hd["v_va"], len(tr_only), hier_reg=0.05,
        )
        m_ho_o = metrics_dict(tr_only, predict_chats(b_tr_only, ho_o, threshold=0.50))
        m_ho_v = metrics_dict(raw_val, predict_chats(b_va_only, ho_v, threshold=0.50))
        holdout_report = {"train_oof_050": m_ho_o, "val_050": m_ho_v}
        print(f"\n=== HOLDOUT ({len(tr_only)} train -> {len(raw_val)} val, th=0.50) ===", flush=True)
        print(f"  train OOF = {m_ho_o['macro']:.6f} | val = {m_ho_v['macro']:.6f}", flush=True)

    test_preds = predict_chats(b_te, cs_t, threshold=0.50)
    if validation:
        holdout_report = {"train_oof_050": m_all, "val_050": metrics_dict(test_chats, test_preds)}
        print(f"  VAL({len(test_chats)}) = {holdout_report['val_050']['macro']:.6f}")
    copy_csv = out / ("val_predictions.csv" if validation else "answer_simple.csv")
    submit(copy_csv, test_chats, test_preds)
    ans_sha = sha256_file(copy_csv)
    prev_backup = out / "answer_blend50_backup.csv"
    stats = _csv_stats(copy_csv, prev_backup if not validation and prev_backup.exists() else None, test_chats)
    print(f"\nValidated {copy_csv} sha256={ans_sha}", flush=True)
    print("CSV stats:", json.dumps(stats, ensure_ascii=False), flush=True)

    if submit_path is not None:
        submit(submit_path, test_chats, test_preds)
        if sha256_file(submit_path) != ans_sha:
            raise RuntimeError("SHA-256 сабмита не совпал с копией")
        print(f"Updated {submit_path} sha256={ans_sha}", flush=True)

    report = {
        "model": "clean_5 + HierChatSM", "threshold": 0.5, "seed": SEED,
        "prediction_split": "val" if validation else "test",
        "versions": _versions(), "results_sha256": sha256_file(results_zip),
        "manifest_sha256": sha256_file(out / "manifest.json"),
        "holdout_sha256": sha256_file(holdout_npz) if holdout_npz else None,
        "eval_code_sha": {name: sha256_file(Path(__file__).with_name(name)) for name in JOB_CODE},
        "weights": w_dict,
        "oof_all": m_all,
        "oof_train_slice": m_tr,
        "oof_val_slice": m_va,
        "vs_blend50": cmp_vs_blend50,
        "strict_holdout": holdout_report,
        "level1": l1_report,
        ("val_stats" if validation else "test_stats"): stats,
        "answer_sha256": ans_sha,
    }
    rep_path = out / "report_simple.json"
    rep_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(f"Wrote {rep_path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_prep = sub.add_parser("prepare", help="Подготовить пакет job.zip для обучения в Colab GPU")
    p_prep.add_argument("data", type=Path)
    p_prep.add_argument("--out", type=Path)
    p_prep.add_argument("--validation", action="store_true", help="Обучаться на train и оценивать val без чтения test")

    p_tr = sub.add_parser("train", help="Обучить 5 моделей Level-1 и HierChatSM Level-2")
    p_tr.add_argument("--stage", choices=("all", "hgb", "ruroberta_large", "cross_enc_roberta", "ruroberta_large_deep", "mdeberta_v3_nli", "l2"), default="all")

    p_ev = sub.add_parser("eval", help="Локально оценить HierChatSM и сформировать сабмит")
    p_ev.add_argument("data", type=Path)
    p_ev.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p_ev.add_argument("--results", type=Path, help="По умолчанию results.zip из --out")
    p_ev.add_argument("--submit", type=Path, default=None, help="Обновить итоговый CSV (например answer.csv)")
    p_ev.add_argument("--holdout", type=Path, help="Дополнительный архив прогнозов прежнего эксперимента на val")

    args = parser.parse_args()
    try:
        if args.cmd == "prepare":
            out = args.out or (Path("artifacts/validation") if args.validation else DEFAULT_OUT)
            cmd_prepare(args.data, out, args.validation)
        elif args.cmd == "train":
            cmd_train(args.stage)
        else:
            cmd_eval(args.data, args.out, args.results or args.out / "results.zip", args.submit, args.holdout)
    except (FileNotFoundError, ValueError, zipfile.BadZipFile) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()

"""Табличная модель Level-1: 5 вложенных OOF TF-IDF представлений + HistGradientBoosting (без CatBoost)."""
from __future__ import annotations

import time

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.svm import LinearSVC

from augmentation import AUG_WEIGHT, build_aug_allow
from dataset import NONE, VERTICALS
from features import Batch, clean

SEED = 42


def chat_full_text(chat) -> str:
    parts = [f"__v_{chat.vertical}__"]
    for side, text in chat.messages:
        parts.append(("S: " if side else "B: ") + clean(text))
    return " ".join(parts)[:1800]


def pack_csr(prefix: str, mat: csr_matrix) -> dict[str, np.ndarray]:
    mat = mat.tocsr()
    return {
        f"{prefix}_data": mat.data.astype(np.int32),
        f"{prefix}_indices": mat.indices.astype(np.int32),
        f"{prefix}_indptr": mat.indptr.astype(np.int32),
        f"{prefix}_shape": np.array(mat.shape, dtype=np.int32),
    }


def load_csr(d, prefix: str) -> csr_matrix:
    return csr_matrix(
        (d[f"{prefix}_data"], d[f"{prefix}_indices"], d[f"{prefix}_indptr"]),
        shape=tuple(d[f"{prefix}_shape"].tolist()),
    )


def extract_count_matrix(tr_texts: list[str], te_texts: list[str], **vec_kwargs) -> tuple[csr_matrix, csr_matrix]:
    """Обезличенная разреженная матрица счётчиков n-грамм без словаря строк."""
    vec = CountVectorizer(**vec_kwargs)
    return vec.fit_transform(tr_texts).tocsr(), vec.transform(te_texts).tocsr()


def tfidf_from_counts(
    x_fit: csr_matrix,
    x_ho: csr_matrix,
    x_te: csr_matrix,
    min_df: int,
    max_features: int | None = None,
) -> tuple[csr_matrix, csr_matrix, csr_matrix]:
    """Строит sublinear TF-IDF строго по обучающим строкам x_fit (эквивалентно TfidfVectorizer)."""
    df = np.bincount(x_fit.indices, minlength=x_fit.shape[1])
    keep = np.flatnonzero(df >= min_df)
    if max_features is not None and len(keep) > max_features:
        tf = np.asarray(x_fit[:, keep].sum(axis=0)).ravel()
        top = np.argpartition(-tf, max_features - 1)[:max_features]
        keep = np.sort(keep[top])
    trf = TfidfTransformer(norm="l2", use_idf=True, smooth_idf=True, sublinear_tf=True)
    return trf.fit_transform(x_fit[:, keep]), trf.transform(x_ho[:, keep]), trf.transform(x_te[:, keep])


def inner_text_view(
    x_tr_parts: list[tuple[csr_matrix, int, int | None]],
    x_te_parts: list[csr_matrix],
    y_fit: np.ndarray,
    w_fit: np.ndarray,
    groups_fit: np.ndarray,
    orig_mask_fit: np.ndarray,
    ho_indices: np.ndarray,
    fit_indices: np.ndarray,
    kind: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Вложенная 5-fold OOF оценка линейного текстового представления внутри внешнего фолда."""
    orig_pos = np.flatnonzero(orig_mask_fit)
    gkf = list(GroupKFold(5, shuffle=True, random_state=SEED).split(
        orig_pos, y_fit[orig_pos], groups_fit[orig_pos]
    ))
    oof_fit = np.zeros(len(fit_indices), dtype=np.float32)
    ext_ho = np.zeros(len(ho_indices), dtype=np.float32)
    ext_te = np.zeros(x_te_parts[0].shape[0], dtype=np.float32)

    for _, inner_ho_o in gkf:
        hold_g = set(groups_fit[orig_pos[inner_ho_o]].tolist())
        inner_ho = np.isin(groups_fit, list(hold_g))
        inner_tr = ~inner_ho

        f_idx = fit_indices[inner_tr]
        h_idx = fit_indices[inner_ho]
        eval_idx = np.concatenate([h_idx, ho_indices])

        mats_tr, mats_ev, mats_te = [], [], []
        for (m_tr, min_df, max_feat), m_te in zip(x_tr_parts, x_te_parts, strict=True):
            xf, xe, xt = tfidf_from_counts(m_tr[f_idx], m_tr[eval_idx], m_te, min_df=min_df, max_features=max_feat)
            mats_tr.append(xf)
            mats_ev.append(xe)
            mats_te.append(xt)
        X_tr = hstack(mats_tr).tocsr() if len(mats_tr) > 1 else mats_tr[0]
        X_ev = hstack(mats_ev).tocsr() if len(mats_ev) > 1 else mats_ev[0]
        X_te = hstack(mats_te).tocsr() if len(mats_te) > 1 else mats_te[0]

        if kind == "char_svm":
            clf = LinearSVC(C=2, dual=True, random_state=SEED)
        elif kind in ("wordchar_lr", "chat_lr"):
            # В scikit-learn 1.10 (CPU) alpha заменяет C из 1.6 (Colab).
            c = 3.0 if kind == "wordchar_lr" else 2.0
            reg = {"alpha": 1 / c} if "alpha" in LogisticRegression().get_params() else {"C": c}
            clf = LogisticRegression(**reg, max_iter=500, random_state=SEED)
        else:
            raise ValueError(kind)

        clf.fit(X_tr, y_fit[inner_tr], sample_weight=w_fit[inner_tr])
        ev_dec = clf.decision_function(X_ev)
        n_h = len(h_idx)
        oof_fit[inner_ho] = ev_dec[:n_h]
        ext_ho += ev_dec[n_h:] / len(gkf)
        ext_te += clf.decision_function(X_te) / len(gkf)
    return oof_fit, ext_ho, ext_te


def build_tabular_payload(chats, chat_folds: np.ndarray, test_chats, test_msgs: set) -> dict[str, np.ndarray]:
    """Готовит обезличенные признаки и count-матрицы для 5-fold обучения hgb + Level-2."""
    all_chats, parent_idx, _, _, allow_masks = build_aug_allow(
        chats, chat_folds, seed=SEED + 100, blocked_msgs=test_msgs
    )
    b_tv = Batch(chats)
    b_all = Batch(all_chats)
    b_te = Batch(test_chats)

    orig_n = len(chats)
    orig_cand_mask = b_all.group < orig_n
    if [it.price for it, m in zip(b_all.items, orig_cand_mask) if m] != [it.price for it in b_tv.items]:
        raise ValueError("Порядок кандидатов в табличном пакете не совпадает с Batch")

    parent_idx_arr = np.asarray(parent_idx, dtype=np.int32)
    allow_arr = np.asarray(allow_masks, dtype=np.int32)
    cand_parent = parent_idx_arr[b_all.group]
    cand_fold = chat_folds[cand_parent].astype(np.int32)
    cand_allow = allow_arr[b_all.group]

    tr_ctx_raw = [c.context for c in b_all.items]
    te_ctx_raw = [c.context for c in b_te.items]
    tr_dlg_raw = [c.dialogue for c in b_all.items]
    te_dlg_raw = [c.dialogue for c in b_te.items]
    tr_ctx = [f"__v_{b_all.chats[g].vertical}__ " + c.context for g, c in zip(b_all.group, b_all.items)]
    te_ctx = [f"__v_{b_te.chats[g].vertical}__ " + c.context for g, c in zip(b_te.group, b_te.items)]
    tr_dlg = [f"__v_{b_all.chats[g].vertical}__ " + c.dialogue for g, c in zip(b_all.group, b_all.items)]
    te_dlg = [f"__v_{b_te.chats[g].vertical}__ " + c.dialogue for g, c in zip(b_te.group, b_te.items)]
    tr_chat_txt = [chat_full_text(c) for c in b_all.chats]
    te_chat_txt = [chat_full_text(c) for c in b_te.chats]

    views = {
        "ctx_char": extract_count_matrix(tr_ctx_raw, te_ctx_raw, analyzer="char", ngram_range=(2, 5), min_df=4),
        "dlg_char": extract_count_matrix(tr_dlg_raw, te_dlg_raw, analyzer="char", ngram_range=(2, 5), min_df=4),
        "ctx_w": extract_count_matrix(tr_ctx, te_ctx, analyzer="word", ngram_range=(1, 2), min_df=3, token_pattern=r"(?u)\b\w+\b|[#@?₽$]"),
        "ctx_c": extract_count_matrix(tr_ctx, te_ctx, analyzer="char_wb", ngram_range=(3, 5), min_df=5),
        "dlg_w": extract_count_matrix(tr_dlg, te_dlg, analyzer="word", ngram_range=(1, 2), min_df=3, token_pattern=r"(?u)\b\w+\b|[#@?₽$]"),
        "dlg_c": extract_count_matrix(tr_dlg, te_dlg, analyzer="char_wb", ngram_range=(3, 5), min_df=5),
        "chat_w": extract_count_matrix(tr_chat_txt, te_chat_txt, analyzer="word", ngram_range=(1, 2), min_df=3),
        "chat_c": extract_count_matrix(tr_chat_txt, te_chat_txt, analyzer="char_wb", ngram_range=(3, 5), min_df=6),
    }

    v_map = {v: i for i, v in enumerate(VERTICALS)}
    arrays: dict[str, np.ndarray] = dict(
        x_all=b_all.x.astype(np.float32),
        extra_all=b_all.extra.astype(np.float32),
        y_all=b_all.y.astype(np.int8),
        group_all=b_all.group.astype(np.int32),
        cand_parent=cand_parent.astype(np.int32),
        cand_fold=cand_fold.astype(np.int32),
        cand_allow=cand_allow.astype(np.int32),
        cand_is_orig=orig_cand_mask.astype(np.int8),
        chat_parent=parent_idx_arr,
        chat_allow=allow_arr,
        chat_y_all=np.array([int(c.target != NONE) for c in b_all.chats], dtype=np.int8),
        x_te=b_te.x.astype(np.float32),
        extra_te=b_te.extra.astype(np.float32),
        group_te=b_te.group.astype(np.int32),
        group_tv=b_tv.group.astype(np.int32),
        v_tv=np.array([v_map[chats[g].vertical] for g in b_tv.group], dtype=np.int64),
        v_te=np.array([v_map[test_chats[g].vertical] for g in b_te.group], dtype=np.int64),
        y_tv=b_tv.y.astype(np.float32),
        chat_folds=chat_folds.astype(np.int32),
        n_tv_chats=np.array(len(chats), dtype=np.int32),
        orig_n=np.array(orig_n, dtype=np.int32),
    )
    for name, (m_tr, m_te) in views.items():
        arrays.update(pack_csr(f"{name}_tr", m_tr))
        arrays.update(pack_csr(f"{name}_te", m_te))
    return arrays


def train_hgb_oof(payload) -> tuple[np.ndarray, np.ndarray]:
    """Обучает 5-fold HistGradientBoostingClassifier поверх x + extra + 5 вложенных TF-IDF views."""
    d = payload if isinstance(payload, dict) else np.load(payload)
    x_all, extra_all = d["x_all"], d["extra_all"]
    y_all, group_all = d["y_all"].astype(np.int32), d["group_all"]
    cand_parent, cand_fold = d["cand_parent"], d["cand_fold"]
    cand_allow, cand_is_orig = d["cand_allow"], d["cand_is_orig"]
    chat_parent, chat_allow = d["chat_parent"], d["chat_allow"]
    chat_y_all = d["chat_y_all"].astype(np.int32)
    x_te, extra_te, group_te = d["x_te"], d["extra_te"], d["group_te"]
    chat_folds, orig_n = d["chat_folds"], int(d["orig_n"])

    n_tv = int((cand_is_orig == 1).sum())
    n_te = len(x_te)
    orig_cand_folds = cand_fold[cand_is_orig == 1]

    ctx_char_tr, ctx_char_te = load_csr(d, "ctx_char_tr"), load_csr(d, "ctx_char_te")
    dlg_char_tr, dlg_char_te = load_csr(d, "dlg_char_tr"), load_csr(d, "dlg_char_te")
    ctx_w_tr, ctx_w_te = load_csr(d, "ctx_w_tr"), load_csr(d, "ctx_w_te")
    ctx_c_tr, ctx_c_te = load_csr(d, "ctx_c_tr"), load_csr(d, "ctx_c_te")
    dlg_w_tr, dlg_w_te = load_csr(d, "dlg_w_tr"), load_csr(d, "dlg_w_te")
    dlg_c_tr, dlg_c_te = load_csr(d, "dlg_c_tr"), load_csr(d, "dlg_c_te")
    chat_w_tr, chat_w_te = load_csr(d, "chat_w_tr"), load_csr(d, "chat_w_te")
    chat_c_tr, chat_c_te = load_csr(d, "chat_c_tr"), load_csr(d, "chat_c_te")

    oof_hgb = np.zeros(n_tv, dtype=np.float32)
    test_hgb = np.zeros(n_te, dtype=np.float32)
    chat_is_orig = np.arange(len(chat_y_all)) < orig_n

    for f in range(5):
        tf = time.monotonic()
        fit_cands = np.flatnonzero((cand_allow & (1 << f)) != 0)
        ho_cands = np.flatnonzero((cand_fold == f) & (cand_is_orig == 1))
        ho_orig_mask = orig_cand_folds == f
        if len(ho_cands) != int(ho_orig_mask.sum()):
            raise RuntimeError(f"[hgb f={f}] Рассинхрон holdout кандидатов")

        y_fit = y_all[fit_cands]
        w_fit = np.where(cand_is_orig[fit_cands] == 1, 1.0, AUG_WEIGHT).astype(np.float32)
        g_fit = cand_parent[fit_cands]
        o_fit = cand_is_orig[fit_cands] == 1

        a_fit, a_ho, a_te = inner_text_view([(ctx_char_tr, 4, None)], [ctx_char_te], y_fit, w_fit, g_fit, o_fit, ho_cands, fit_cands, "char_svm")
        u_fit, u_ho, u_te = inner_text_view([(dlg_char_tr, 4, None)], [dlg_char_te], y_fit, w_fit, g_fit, o_fit, ho_cands, fit_cands, "char_svm")
        wc_fit, wc_ho, wc_te = inner_text_view([(ctx_w_tr, 3, None), (ctx_c_tr, 5, None)], [ctx_w_te, ctx_c_te], y_fit, w_fit, g_fit, o_fit, ho_cands, fit_cands, "wordchar_lr")
        wd_fit, wd_ho, wd_te = inner_text_view([(dlg_w_tr, 3, None), (dlg_c_tr, 5, None)], [dlg_w_te, dlg_c_te], y_fit, w_fit, g_fit, o_fit, ho_cands, fit_cands, "wordchar_lr")

        fit_chats = np.flatnonzero((chat_allow & (1 << f)) != 0)
        ho_chats = np.flatnonzero(chat_folds == f)
        ch_fit, ch_ho, ch_te = inner_text_view(
            [(chat_w_tr, 3, 60000), (chat_c_tr, 6, 60000)],
            [chat_w_te, chat_c_te],
            chat_y_all[fit_chats],
            np.where(chat_is_orig[fit_chats], 1.0, AUG_WEIGHT).astype(np.float32),
            chat_parent[fit_chats],
            chat_is_orig[fit_chats],
            ho_chats,
            fit_chats,
            "chat_lr",
        )
        chat_score = np.zeros(len(chat_y_all), dtype=np.float32)
        chat_score[fit_chats] = ch_fit
        chat_score[ho_chats] = ch_ho

        lin_fit = np.column_stack([a_fit, u_fit, wc_fit, wd_fit, chat_score[group_all[fit_cands]]]).astype(np.float32)
        lin_ho = np.column_stack([a_ho, u_ho, wc_ho, wd_ho, chat_score[group_all[ho_cands]]]).astype(np.float32)
        lin_te = np.column_stack([a_te, u_te, wc_te, wd_te, ch_te[group_te]]).astype(np.float32)

        clf = HistGradientBoostingClassifier(
            max_iter=350, learning_rate=0.05, max_leaf_nodes=31,
            min_samples_leaf=25, l2_regularization=2.0, random_state=SEED + f,
        )
        clf.fit(np.column_stack([x_all[fit_cands], extra_all[fit_cands], lin_fit]), y_fit, sample_weight=w_fit)
        oof_hgb[ho_orig_mask] = clf.predict_proba(np.column_stack([x_all[ho_cands], extra_all[ho_cands], lin_ho]))[:, 1].astype(np.float32)
        test_hgb += clf.predict_proba(np.column_stack([x_te, extra_te, lin_te]))[:, 1].astype(np.float32) / 5.0
        print(f"  [hgb f={f}] done in {time.monotonic() - tf:.1f}s", flush=True)

    return oof_hgb, test_hgb

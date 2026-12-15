"""Тесты моделей Level-1, Level-2 HierChatSM и разбиения фолдов пайплайна."""
import unittest

import numpy as np
import torch
from torch import nn

from dataset import Chat, NONE, VERTICALS
from features import Batch, best_per_chat, predict_chats
from models import (
    CrossEncoderTop,
    TopBackboneHead,
    build_pairs_aligned,
    chat_softmax_loss,
    fit_hier_chat_softmax_oof,
    make_noise_regex,
    safe_logit,
)
from pipeline import make_tv_folds


class _DummyLayer(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.lin = nn.Linear(d, d)

    def forward(self, h, attention_mask=None):
        return (self.lin(h),)


class PipelineTests(unittest.TestCase):
    def test_make_tv_folds_stratified(self):
        chats, is_val = [], []
        idx = 0
        for iv in (0, 1):
            for v in VERTICALS:
                for pos in (0, 1):
                    for _ in range(5):
                        idx += 1
                        chats.append(Chat(f"c{idx}", v, ((False, f"за {1000 + idx}"),), f"{1000 + idx}" if pos else NONE))
                        is_val.append(iv)
        folds = make_tv_folds(chats, np.array(is_val, dtype=np.int8), seed=42)
        self.assertEqual(len(folds), len(chats))
        self.assertEqual(set(folds.tolist()), {0, 1, 2, 3, 4})

    def test_hier_chat_softmax_and_predict_chats(self):
        chats = []
        for i in range(40):
            v = VERTICALS[i % 4]
            if i % 2 == 0:
                chats.append(Chat(f"pos_{i}", v, ((False, f"За {5000 + i * 10} заберу"),), f"{5000 + i * 10}"))
            else:
                chats.append(Chat(f"neg_{i}", v, ((False, f"Подскажите по {100 + i} шт?"),), NONE))
        batch = Batch(chats)
        folds = np.array([i % 5 for i in range(len(chats))], dtype=np.int32)
        v_map = {v: i for i, v in enumerate(VERTICALS)}
        v_tr = np.array([v_map[chats[g].vertical] for g in batch.group], dtype=np.int64)
        y = batch.y.astype(np.float32)

        rng = np.random.default_rng(7)
        L = np.column_stack([
            np.where(y > 0.5, 2.0, -2.0) + rng.normal(0, 0.4, len(y)),
            np.where(y > 0.5, 1.5, -1.5) + rng.normal(0, 0.5, len(y)),
        ]).astype(np.float32)

        oof_p, ev_p, w_h = fit_hier_chat_softmax_oof(L, y, batch.group, folds, L[:5], v_tr, v_tr[:5], len(chats))
        self.assertEqual(oof_p.shape, (len(y),))
        self.assertEqual(ev_p.shape, (5,))
        self.assertEqual(w_h.shape, (4, 2))
        self.assertTrue(np.isfinite(oof_p).all() and np.isfinite(ev_p).all())
        self.assertGreater(float(oof_p[y > 0.5].mean()), float(oof_p[y < 0.5].mean()) + 0.5)

        winners = best_per_chat(batch, oof_p)
        preds = predict_chats(batch, oof_p, threshold=0.50)
        self.assertEqual(len(winners), len(chats))
        self.assertEqual(len(preds), len(chats))
        self.assertTrue(all(p == c.target for p, c in zip(preds, chats)))

    def test_neural_heads_and_chat_softmax_loss(self):
        d = 16
        layers = nn.ModuleList([_DummyLayer(d)])
        h = torch.randn(2, 8, d)
        am = torch.zeros(2, 1, 1, 8)
        rows = torch.tensor([0, 0, 1])
        cols = torch.tensor([2, 5, 3])

        for msd in (False, True):
            net = TopBackboneHead(layers, d, msd=msd)
            logits = net(h, am, rows, cols)
            self.assertEqual(logits.shape, (3,))
            loss = chat_softmax_loss(
                logits,
                torch.tensor([0.0, 1.0, 0.0]),
                torch.tensor([1.0, 1.0, 1.0]),
                net.none_bias,
                (2, 2, torch.tensor([0, 0, 1]), torch.tensor([0, 1, 0]), torch.tensor([0, 3]), torch.tensor([1.0, 1.0])),
            )
            self.assertTrue(torch.isfinite(loss))
            loss.backward()

        ce = CrossEncoderTop(layers, d)
        ce_logits = ce(h, am, torch.tensor([2, 4]))
        self.assertEqual(ce_logits.shape, (2,))

    def test_pairs_aligned_with_batch_and_safe_logit(self):
        chats = [
            Chat("c1", "Goods", ((True, "Цена 1000"), (False, "За 800 или 900?"))),
            Chat("c2", "Services", ((False, "Привет"),)),
        ]
        batch = Batch(chats)
        pairs = build_pairs_aligned(chats, make_noise_regex("<mask>"))
        self.assertEqual([p[2] for p in pairs], [it.price for it in batch.items])
        z = safe_logit(np.array([0.0, 0.5, 1.0], dtype=np.float32))
        self.assertTrue(np.isfinite(z).all())
        self.assertAlmostEqual(float(z[1]), 0.0, places=5)


if __name__ == "__main__":
    unittest.main()

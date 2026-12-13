"""Проверка добавления Cross-Encoder к текущей модели на реальной val."""
import argparse
from pathlib import Path

import numpy as np

from compare import read_predictions
from dataset import read_data, score, submit
from service_pairs import OUT, SEED, answers, pairs
from solve import Batch, THRESHOLDS, predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, default=[SEED])
    args = parser.parse_args()
    val = read_data(args.data, "val")
    reference = read_predictions(OUT.parent / "hybrid_val.csv", val)
    batch = Batch(val)
    selected = np.array([c.vertical == "Services" for c in val])[batch.group]
    base = np.load(OUT.parent / "baseline_val.npy")
    old = predict(val, batch.best(base), THRESHOLDS)
    indices = [i for i, c in enumerate(val) if c.vertical == "Services"]
    if any(old[i] != reference[i] for i in indices):
        raise ValueError("Проверьте версию базовой модели")
    services = [val[i] for i in indices]
    items = pairs(services)
    expected = [(indices[p.group], p.price) for p in items]
    actual = [(batch.group[i], batch.items[i].price) for i in np.flatnonzero(selected)]
    if actual != expected:
        raise ValueError("Разный порядок кандидатов")

    for name in ("real", "augmented"):
        runs = [np.load(OUT / f"{name}_{seed}.npy") for seed in args.seeds]
        for label, neural in [*zip(args.seeds, runs), ("ensemble", np.mean(runs, axis=0))]:
            if neural.shape != (len(items),) or not np.isfinite(neural).all():
                raise ValueError("Повреждён массив вероятностей")
            direct = answers(services, items, neural)
            joint = base.copy()
            joint[selected] = .75 * base[selected] + .25 * neural
            mixed = predict(val, batch.best(joint), THRESHOLDS)
            for variant, prices in [(name, direct), ("mix_" + name, [mixed[i] for i in indices])]:
                output = reference.copy()
                for i, price in zip(indices, prices, strict=True):
                    output[i] = price
                if label == "ensemble":
                    submit(OUT / f"{variant}_val.csv", val, output)
                metrics = score(val, output)
                print(variant, label, metrics["Services"], "macro", np.mean([r[-1] for r in metrics.values()]))


if __name__ == "__main__":
    main()

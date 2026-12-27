"""Train the model, then compare it with the baselines on games it has never seen.

    python -m airtime.train --data data/simulated
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .baselines import BASELINES
from .data import ROLES, graded, load_plays, rmse, split_by_time
from .model import MovementModel, load, make_batch, predict, save


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def error_by_time(plays, preds):
    """Mean distance from the truth, in yards, at each tenth of a second."""
    T = max(p.future.shape[1] for p in plays)
    total, count = np.zeros(T), np.zeros(T)
    for play, pred in zip(plays, preds):
        mask, t = graded(play), play.future.shape[1]
        total[:t] += (np.linalg.norm(pred - play.future, axis=-1) * mask).sum(axis=0)
        count[:t] += mask.sum(axis=0)
    return [round(float(a / n), 3) if n >= 30 else None for a, n in zip(total, count)]


def error_by_role(plays, preds):
    out = {}
    for r, role in enumerate(ROLES):
        errs = [np.linalg.norm(q - p.future, axis=-1)[graded(p) & (p.roles == r)[:, None]] for p, q in zip(plays, preds)]
        errs = np.concatenate(errs)
        if len(errs):
            out[role] = round(float(errs.mean()), 3)
    return out


def score_on_test(out, test, data, device):
    """Compare the saved model with the baselines and write metrics.json."""
    model = load(out / "model.pt", device)
    report = {}
    for name, preds in {**{n: [f(p) for p in test] for n, f in BASELINES.items()}, "Model": predict(model, test)}.items():
        report[name] = {"rmse": round(rmse(test, preds), 4), "by_time": error_by_time(test, preds),
                        "by_role": error_by_role(test, preds)}
    (out / "metrics.json").write_text(json.dumps({"data": data, "test_plays": len(test), "results": report}, indent=2))

    print(f"\n{'':22}{'test RMSE':>10}   average miss in yards, by role")
    for name, r in report.items():
        print(f"{name:22}{r['rmse']:>10.3f}   " + ", ".join(f"{k} {v:.2f}" for k, v in r["by_role"].items()))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/simulated")
    ap.add_argument("--out", default="runs/latest")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--width", type=int, default=96)
    ap.add_argument("--limit", type=int, help="use only the first N plays")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--skip-test", action="store_true", help="stop after validation; use this while choosing settings")
    ap.add_argument("--test-only", action="store_true", help="score the model already saved in --out")
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    device = pick_device()
    train, val, test = split_by_time(load_plays(a.data, a.limit))
    print(f"{len(train)} training, {len(val)} validation and {len(test)} test plays, on {device}")

    if a.test_only:
        return score_on_test(Path(a.out), test, a.data, device)

    model = MovementModel(a.width).to(device)
    steps = a.epochs * -(-len(train) // a.batch)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-2)
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps, pct_start=0.1)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    best = float("inf")
    for epoch in range(1, a.epochs + 1):
        model.train()
        order = rng.permutation(len(train))
        losses = []
        for i in range(0, len(order), a.batch):
            chunk = [train[j] for j in order[i:i + a.batch]]
            batch = make_batch(chunk, device, mirror=rng.random(len(chunk)) < 0.5)
            miss = torch.nn.functional.huber_loss(model(batch), batch["future"], reduction="none").sum(-1)
            loss = (miss * batch["weight"]).sum() / batch["weight"].sum()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            schedule.step()
            losses.append(loss.item())
        score = rmse(val, predict(model, val))
        if score < best:
            best = score
            save(model, out / "model.pt")
        print(f"epoch {epoch:3d}  loss {np.mean(losses):.4f}  validation RMSE {score:.4f}{'  saved' if score == best else ''}")

    # The test games are used once, here, with the epoch that did best on validation.
    if not a.skip_test:
        score_on_test(out, test, a.data, device)


if __name__ == "__main__":
    main()

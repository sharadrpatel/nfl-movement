"""Build docs/index.html: a page where visitors move the ball and the trained model reacts.

    python -m airtime.demo

The page holds the model itself, so it needs no server. It must never hold NFL tracking data:
the starting positions come from the simulator, and only the test scores come from real plays.
"""
import argparse
import base64
import json
import tempfile
from pathlib import Path

import numpy as np

from .data import load_plays
from .model import load
from .synth import write_dataset

ROOT = Path(__file__).parent.parent


def pack(model):
    """Return ([[name, length], ...], base64 of every weight as a 16-bit float)."""
    state = {k: v.detach().cpu().numpy().ravel() for k, v in model.state_dict().items()}
    flat = np.concatenate(list(state.values())).astype("<f2")
    return [[k, len(v)] for k, v in state.items()], base64.b64encode(flat.tobytes()).decode()


def setups(count=6, seed=11):
    """Simulated moments of release, evenly spread from short throws to long ones."""
    with tempfile.TemporaryDirectory() as d:
        write_dataset(d, games=4, plays_per_game=15, seed=seed)
        plays = load_plays(d)
    distance = [np.linalg.norm(p.ball - p.history[p.roles == 3][0, -1, :2]) for p in plays]
    order = np.argsort(distance)
    chosen = [plays[order[i]] for i in np.linspace(5, len(order) - 6, count).round().astype(int)]
    return [{"ball": p.ball.round(1).tolist(),
             "players": [{"role": int(r), "history": h.round(3).tolist()} for r, h in zip(p.roles, p.history.astype(float))]}
            for p in chosen]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=ROOT / "model/air-time.pt")
    ap.add_argument("--metrics", default=ROOT / "results/metrics.json")
    ap.add_argument("--out", default=ROOT / "docs/index.html")
    a = ap.parse_args()
    shapes, weights = pack(load(a.model))
    metrics = json.loads(Path(a.metrics).read_text())
    data = {"setups": setups(), "shapes": shapes, "weights": weights, "test_plays": metrics["test_plays"],
            "results": {k: v["by_time"] for k, v in metrics["results"].items()}}
    page = (ROOT / "viewer/demo.html").read_text()
    page = page.replace("/*MODEL*/", (ROOT / "viewer/model.js").read_text())
    page = page.replace("/*DATA*/null", json.dumps(data, separators=(",", ":")))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(page)
    print(f"Wrote {a.out} ({len(page) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()

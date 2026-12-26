"""Write viewer/plays.json: a sample of test plays with predictions, for the browser viewer.

    python -m airtime.export --data data/simulated --run runs/latest
    python -m http.server -d viewer      # then open http://localhost:8000
"""
import argparse
import json
from pathlib import Path

import numpy as np

from .baselines import constant_velocity
from .data import ROLES, graded, load_plays, rmse, split_by_time
from .model import load, predict


def points(a):
    return [[round(float(x), 2), round(float(y), 2)] for x, y in a]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/simulated")
    ap.add_argument("--run", default="runs/latest")
    ap.add_argument("--out", default="viewer/plays.json")
    ap.add_argument("--count", type=int, default=12)
    a = ap.parse_args()

    _, _, test = split_by_time(load_plays(a.data))
    preds = predict(load(Path(a.run) / "model.pt"), test)
    scores = [rmse([p], [q]) if graded(p).any() else np.inf for p, q in zip(test, preds)]
    order = [i for i in np.argsort(scores) if np.isfinite(scores[i])]
    # Evenly spaced from the best play to the worst, so the viewer shows failures too.
    chosen = [order[i] for i in np.linspace(0, len(order) - 1, min(a.count, len(order))).round().astype(int)]

    plays = []
    for i in chosen:
        play, pred, cv = test[i], preds[i], constant_velocity(test[i])
        players = []
        for j, role in enumerate(play.roles):
            person = {"name": play.names[j], "pos": play.positions[j], "role": ROLES[role],
                      "before": points(play.history[j, play.seen[j], :2])}
            if play.scored[j]:
                ok = play.future_ok[j]
                person.update(after=points(play.future[j, ok]), model=points(pred[j, ok]), straight=points(cv[j, ok]))
            players.append(person)
        plays.append({"id": f"{play.game_id}-{play.play_id}", "rmse": round(scores[i], 2),
                      "ball": points([play.ball])[0], "frames": play.future.shape[1], "players": players})

    metrics = json.loads((Path(a.run) / "metrics.json").read_text())
    Path(a.out).write_text(json.dumps({
        "simulated": "simulated" in a.data, "test_plays": metrics["test_plays"], "plays": plays,
        "results": metrics["results"]}, separators=(",", ":")))
    print(f"Wrote {len(plays)} plays to {a.out}")


if __name__ == "__main__":
    main()

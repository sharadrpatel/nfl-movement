import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from airtime import demo, synth
from airtime.data import load_plays
from airtime.model import load, predict

ROOT = Path(__file__).parent.parent


@pytest.mark.skipif(not shutil.which("node"), reason="needs Node.js")
def test_browser_model_matches_pytorch(tmp_path):
    synth.write_dataset(tmp_path, games=3, plays_per_game=4, seed=5)
    plays = [p for p in load_plays(tmp_path) if p.seen.all()]
    model = load(ROOT / "model/air-time.pt")
    shapes, weights = demo.pack(model)
    cases = [{"players": [{"role": int(r), "history": h.tolist()} for r, h in zip(p.roles, p.history)],
              "ball": p.ball.tolist(), "frames": p.future.shape[1]} for p in plays]
    (tmp_path / "in.json").write_text(json.dumps({"shapes": shapes, "weights": weights, "cases": cases}))
    script = ("const m=require(process.argv[1]),d=JSON.parse(require('fs').readFileSync(process.argv[2]));"
              "const f=m(d.shapes,d.weights);console.log(JSON.stringify(d.cases.map(c=>f(c.players,c.ball,c.frames))))")
    out = subprocess.run(["node", "-e", script, str(ROOT / "viewer/model.js"), str(tmp_path / "in.json")],
                         capture_output=True, text=True, check=True).stdout
    for ours, theirs in zip(json.loads(out), predict(model, plays), strict=True):
        np.testing.assert_allclose(ours, theirs, atol=0.02)

import numpy as np
import pandas as pd
import pytest
import torch

from airtime import baselines, synth
from airtime.data import FIELD_X, FIELD_Y, graded, load_plays, rmse, split_by_time
from airtime.model import MovementModel, make_batch, predict


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    d = tmp_path_factory.mktemp("sim")
    synth.write_dataset(d, games=6, plays_per_game=5, seed=3)
    return d


@pytest.fixture(scope="module")
def plays(folder):
    return load_plays(folder)


def test_every_play_loads_and_faces_right(plays):
    assert len(plays) == 30
    assert {p.flipped for p in plays} == {True, False}
    for p in plays:
        passer = p.history[p.roles == 3][0, -1, 0]
        routes = p.history[np.isin(p.roles, [0, 2]), -1, 0]
        assert routes.mean() > passer  # receivers are downfield of the passer


def test_velocity_agrees_with_positions(plays):
    # Catches mistakes in the angle convention and in flipping.
    for p in plays:
        moved = (p.history[:, -1, :2] - p.history[:, -2, :2]) * 10
        assert np.abs(moved - p.history[:, -1, 2:4]).max() < 0.35


def test_future_continues_from_history(plays):
    for p in plays:
        i = np.flatnonzero(p.scored)
        assert np.linalg.norm(p.future[i, 0] - p.history[i, -1, :2], axis=1).max() < 1.5


def test_flipping_keeps_distances(folder, plays):
    raw = pd.concat(pd.read_csv(f) for f in sorted(folder.glob("input_*")))
    p = next(p for p in plays if p.flipped)
    rows = raw[(raw.game_id == p.game_id) & (raw.play_id == p.play_id)]
    rows = rows[rows.frame_id == rows.frame_id.max()].sort_values("nfl_id")
    np.testing.assert_allclose(FIELD_X - rows.x, p.history[:, -1, 0], atol=1e-3)
    np.testing.assert_allclose(FIELD_Y - rows.y, p.history[:, -1, 1], atol=1e-3)


def test_split_keeps_games_apart_and_in_order(plays):
    train, val, test = split_by_time(plays)
    a, b, c = ({p.game_id for p in s} for s in (train, val, test))
    assert not (a & b or b & c or a & c)
    assert max(a) < min(b) and max(b) < min(c)


def test_metric(plays):
    assert rmse(plays, [p.future for p in plays]) == 0
    assert rmse(plays, [p.future + (3, 4) for p in plays]) == pytest.approx((25 / 2) ** 0.5, rel=1e-4)


def test_ungraded_players_do_not_count(plays):
    preds = [np.where(graded(p)[..., None], p.future, 999) for p in plays]
    assert rmse(plays, preds) == 0


def test_receiver_baseline_ends_at_the_ball(plays):
    for p in plays:
        end = baselines.receiver_meets_ball(p)[p.roles == 0][0, -1]
        np.testing.assert_allclose(end, p.ball, atol=1e-3)


def test_untrained_model_equals_constant_velocity(plays):
    for p, pred in zip(plays, predict(MovementModel(), plays)):
        inside = baselines.constant_velocity(p)
        margin = 0.01  # the baseline stops at the edge of the field, so skip positions there
        ok = (inside > margin).all(-1) & (inside < (FIELD_X - margin, FIELD_Y - margin)).all(-1)
        np.testing.assert_allclose(pred[ok], inside[ok], atol=1e-3)


def test_batching_does_not_change_predictions(plays):
    torch.manual_seed(0)
    model = MovementModel()
    torch.nn.init.normal_(model.decode[-1].weight, std=0.1)
    together, alone = predict(model, plays), [predict(model, [p])[0] for p in plays]
    for a, b in zip(together, alone):
        np.testing.assert_allclose(a, b, atol=2e-3)


def test_model_never_sees_the_future(plays):
    model = MovementModel()
    torch.nn.init.normal_(model.decode[-1].weight, std=0.1)
    model.eval()
    batch = make_batch(plays[:4])
    before = model(batch)
    batch["future"] = torch.randn_like(batch["future"])
    batch["weight"] = torch.zeros_like(batch["weight"])
    torch.testing.assert_close(before, model(batch))

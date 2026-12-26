"""Load Big Data Bowl 2026 tracking files and turn each pass play into arrays.

Coordinates are yards. x runs along the field (0-120, end zones included) and y across it
(0-53.3). Angles are degrees clockwise from the +y axis. Frames are 0.1 s apart.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

FIELD_X, FIELD_Y = 120.0, 53.3
FPS = 10
HISTORY = 10  # frames before the throw that the model sees
ROLES = ["Targeted Receiver", "Defensive Coverage", "Other Route Runner", "Passer"]


@dataclass
class Play:
    game_id: int
    play_id: int
    flipped: bool
    nfl_ids: np.ndarray    # [P]
    names: list
    positions: list
    roles: np.ndarray      # [P] index into ROLES
    history: np.ndarray    # [P, HISTORY, 6] x, y, vx, vy, facing_x, facing_y
    seen: np.ndarray       # [P, HISTORY] False where a player has no frame that early
    ball: np.ndarray       # [2] where the pass lands
    scored: np.ndarray     # [P] True for players the competition grades
    future: np.ndarray     # [P, T, 2] true positions while the ball is in the air
    future_ok: np.ndarray  # [P, T] True where `future` is known


INPUT_COLUMNS = {"game_id", "play_id", "player_to_predict", "nfl_id", "frame_id", "play_direction", "player_name",
                 "player_position", "player_role", "x", "y", "s", "dir", "o", "ball_land_x", "ball_land_y"}
OUTPUT_COLUMNS = {"game_id", "play_id", "nfl_id", "frame_id", "x", "y"}


def _read(path, needed):
    df = pd.read_csv(path)
    missing = needed - set(df.columns)
    if missing:
        raise SystemExit(f"{path} is missing columns: {', '.join(sorted(missing))}. Found: {', '.join(df.columns)}")
    return df


def _flip(df, left):
    """Turn plays so the offense always moves toward +x."""
    df.loc[left, "x"] = FIELD_X - df.loc[left, "x"]
    df.loc[left, "y"] = FIELD_Y - df.loc[left, "y"]


def load_plays(folder, limit=None):
    """Read every input_*.csv in `folder` with its matching output_*.csv."""
    folder = Path(folder)
    inputs = sorted(folder.glob("input_*.csv"))
    if not inputs:
        raise SystemExit(f"No input_*.csv files in {folder}. See 'Get the real data' in the README.")
    plays = []
    for path in inputs:
        plays += _load_week(path, path.with_name(path.name.replace("input_", "output_", 1)))
        if limit and len(plays) >= limit:
            return plays[:limit]
    return plays


def _load_week(input_path, output_path):
    key = ["game_id", "play_id"]
    before, after = _read(input_path, INPUT_COLUMNS), _read(output_path, OUTPUT_COLUMNS)

    left = before["play_direction"].str.lower() == "left"
    _flip(before, left)
    before.loc[left, "ball_land_x"] = FIELD_X - before.loc[left, "ball_land_x"]
    before.loc[left, "ball_land_y"] = FIELD_Y - before.loc[left, "ball_land_y"]
    before.loc[left, ["dir", "o"]] += 180
    direction = before.drop_duplicates(key)[key + ["play_direction"]]
    after = after.merge(direction, on=key, how="left", validate="many_to_one")
    _flip(after, after["play_direction"].str.lower() == "left")

    heading, facing = np.radians(before["dir"].fillna(0)), np.radians(before["o"].fillna(0))
    before["vx"], before["vy"] = before["s"] * np.sin(heading), before["s"] * np.cos(heading)
    before["fx"], before["fy"] = np.sin(facing), np.cos(facing)

    after_by_play = dict(list(after.groupby(key)))
    plays = []
    for ids, rows in before.groupby(key):
        if ids not in after_by_play:
            continue
        plays.append(_build_play(ids, rows, after_by_play[ids]))
    return plays


def _build_play(ids, rows, after):
    release = rows["frame_id"].max()
    last = rows[rows["frame_id"] == release].sort_values("nfl_id")
    ids_here = last["nfl_id"].to_numpy()
    index = {n: i for i, n in enumerate(ids_here)}
    P, T = len(ids_here), int(after["frame_id"].max())

    recent = rows[(rows["frame_id"] > release - HISTORY) & rows["nfl_id"].isin(index)]
    who = recent["nfl_id"].map(index).to_numpy()
    when = (recent["frame_id"] - release + HISTORY - 1).to_numpy()
    history = np.zeros((P, HISTORY, 6), np.float32)
    seen = np.zeros((P, HISTORY), bool)
    history[who, when] = recent[["x", "y", "vx", "vy", "fx", "fy"]].to_numpy()
    seen[who, when] = True

    after = after[after["nfl_id"].isin(index)]
    who, when = after["nfl_id"].map(index).to_numpy(), after["frame_id"].to_numpy() - 1
    future = np.zeros((P, T, 2), np.float32)
    future_ok = np.zeros((P, T), bool)
    future[who, when] = after[["x", "y"]].to_numpy()
    future_ok[who, when] = True

    first = last.iloc[0]
    return Play(
        game_id=int(ids[0]), play_id=int(ids[1]), flipped=first["play_direction"].lower() == "left",
        nfl_ids=ids_here, names=last["player_name"].tolist(), positions=last["player_position"].tolist(),
        roles=np.array([ROLES.index(r) for r in last["player_role"]]),
        history=history, seen=seen,
        ball=last[["ball_land_x", "ball_land_y"]].iloc[0].to_numpy(np.float32),
        scored=last["player_to_predict"].astype(str).str.lower().eq("true").to_numpy(),
        future=future, future_ok=future_ok,
    )


def split_by_time(plays, val=0.15, test=0.15):
    """Train on the earliest games, tune on later ones, test on the latest.

    Game ids start with the date, so sorting them sorts by time. Splitting whole games
    matters: plays from one game share players and tactics, so a random split leaks.
    """
    games = sorted({p.game_id for p in plays})
    if len(games) < 3:
        raise SystemExit("Need at least 3 games to split into train, validation and test.")
    n_val, n_test = max(1, round(len(games) * val)), max(1, round(len(games) * test))
    val_games = set(games[-n_val - n_test:-n_test])
    test_games = set(games[-n_test:])
    return ([p for p in plays if p.game_id not in val_games | test_games],
            [p for p in plays if p.game_id in val_games],
            [p for p in plays if p.game_id in test_games])


def graded(play):
    """[P, T] mask of the positions that count toward the score."""
    return play.scored[:, None] & play.future_ok


def rmse(plays, predictions):
    """The competition metric: root of the mean squared error over x and y together."""
    total = count = 0
    for play, pred in zip(plays, predictions, strict=True):
        mask = graded(play)
        total += float(((pred - play.future)[mask] ** 2).sum())
        count += 2 * int(mask.sum())
    return (total / count) ** 0.5

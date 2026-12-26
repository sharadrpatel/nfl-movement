"""Simulated plays in the competition's file format.

These exist so the whole project runs, and can be tested in CI, without the NFL's data,
which cannot be redistributed. The players follow a few simple rules. Scores on this data
say that the code works. They say nothing about how well it predicts real football.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .data import FIELD_X, FIELD_Y

DT = 0.1
# Each route: (seconds until the break, new heading in degrees from straight upfield, speed)
ROUTES = {"go": (9.0, 0, 8.6), "post": (1.5, 32, 8.0), "corner": (1.5, -35, 7.8), "out": (1.1, -88, 7.0),
          "in": (1.2, 88, 7.0), "slant": (0.4, 55, 7.2), "hitch": (1.2, 180, 4.0), "cross": (0.6, 75, 7.0)}


class Runner:
    """A point that turns and accelerates toward a target velocity at a human rate."""

    def __init__(self, pos, top_speed, rng):
        self.pos, self.vel = np.array(pos, float), np.zeros(2)
        self.top, self.accel = top_speed, rng.uniform(5.5, 8.5)
        self.track = []

    def step(self, want, rng):
        speed = np.linalg.norm(want)
        if speed > self.top:
            want = want * self.top / speed
        change = want - self.vel
        size = np.linalg.norm(change)
        limit = self.accel * DT
        self.vel += change * min(1, limit / size) if size > 0 else 0
        self.vel += rng.normal(0, 0.06, 2)
        moved = self.pos + self.vel * DT
        moved[1] = np.clip(moved[1], 0.2, FIELD_Y - 0.2)  # stay in bounds
        self.vel = (moved - self.pos) / DT
        self.pos = moved
        self.track.append((*self.pos, *self.vel))


def _direction(angle):
    a = np.radians(angle)
    return np.array([np.cos(a), np.sin(a)])


def simulate_play(rng):
    line = rng.uniform(25, 85)
    lanes = np.sort(rng.uniform(4, FIELD_Y - 4, 5))
    receivers, plans = [], []
    for y in lanes:
        receivers.append(Runner((line - rng.uniform(0.5, 1.5), y), rng.uniform(8.0, 9.8), rng))
        name = rng.choice(list(ROUTES))
        side = 1 if y < FIELD_Y / 2 else -1  # positive angles break toward the middle
        plans.append((ROUTES[name][0] * rng.uniform(0.85, 1.15), ROUTES[name][1] * side, ROUTES[name][2]))
    passer = Runner((line - 5, FIELD_Y / 2), 6, rng)
    man = rng.random() < 0.5
    defenders = [Runner((line + rng.uniform(3, 8), y + rng.normal(0, 1.2)), rng.uniform(8.0, 9.6), rng) for y in lanes]
    defenders += [Runner((line + rng.uniform(11, 17), y), rng.uniform(8.2, 9.6), rng) for y in (17, 36)]
    zones = [d.pos + (rng.uniform(3, 9), 0) for d in defenders]

    throw_at = int(rng.uniform(1.8, 3.4) / DT)
    target = int(rng.integers(5))
    everyone = [passer, *receivers, *defenders]
    ball, land = None, None
    t = 0
    while land is None or t < land:
        if t == throw_at:
            r = receivers[target]
            air = np.clip(np.linalg.norm(r.pos + r.vel - passer.pos) / 19 + rng.normal(0.1, 0.1), 0.6, 3.2)
            land = throw_at + int(round(air / DT))
            ball = r.pos + r.vel * air * rng.uniform(0.75, 1.0) + rng.normal(0, 1.1, 2)
            ball = np.clip(ball, (1, 0.5), (FIELD_X - 1, FIELD_Y - 0.5))
        thrown = ball is not None
        left = max((land - t) * DT, DT) if thrown else None

        for i, (r, (cut, angle, speed)) in enumerate(zip(receivers, plans)):
            if thrown and i == target:
                want = (ball - r.pos) / left
            else:
                want = _direction(0 if t * DT < cut else angle) * speed
            r.step(want, rng)
        passer.step(np.array([-1.2 if t < 15 else 0.0, 0.0]), rng)
        for i, d in enumerate(defenders):
            gap = np.linalg.norm(ball - d.pos) if thrown else 99
            reacts = thrown and t > throw_at + 2 and (gap < 14 or (man and i == target))
            if reacts:
                want = (ball - d.pos) / max(left, 0.3)
            elif man and i < 5:
                r = receivers[i]
                want = r.vel + 1.4 * (r.pos + (1.2, 0) - d.pos)
            else:
                want = 0.9 * (zones[i] - d.pos)
            d.step(want, rng)
        t += 1
    roles = ["Passer"] + ["Targeted Receiver" if i == target else "Other Route Runner" for i in range(5)]
    roles += ["Defensive Coverage"] * len(defenders)
    graded = [role == "Targeted Receiver" or (role == "Defensive Coverage" and
              np.linalg.norm(np.array(p.track[throw_at][:2]) - ball) < 18) for role, p in zip(roles, everyone)]
    return everyone, roles, graded, throw_at, land, ball, line


def write_dataset(out, games=60, plays_per_game=30, seed=0):
    rng = np.random.default_rng(seed)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    weeks = max(1, games // 15)
    positions = ["QB", "WR", "WR", "TE", "WR", "RB", "CB", "CB", "ILB", "CB", "OLB", "FS", "SS"]
    for week in range(weeks):
        before, after = [], []
        for g in range(week * games // weeks, (week + 1) * games // weeks):
            game_id = 2023090000 + (week + 1) * 1000 + g
            for play_id in range(1, plays_per_game + 1):
                people, roles, graded, throw_at, land, ball, line = simulate_play(rng)
                left = rng.random() < 0.5
                mirror = (lambda x, y: (FIELD_X - x, FIELD_Y - y)) if left else (lambda x, y: (x, y))
                ball_x, ball_y = mirror(*ball)
                for i, (person, role, score) in enumerate(zip(people, roles, graded)):
                    track = np.array(person.track)
                    nfl_id = 90000 + i
                    prev = 0.0
                    for f, (x, y, vx, vy) in enumerate(track[:throw_at]):
                        speed = float(np.hypot(vx, vy))
                        angle = np.degrees(np.arctan2(vx, vy)) + (180 if left else 0)
                        x, y = mirror(x, y)
                        before.append((game_id, play_id, score, nfl_id, f + 1, "left" if left else "right",
                                       round(FIELD_X - line if left else line), f"Sim {positions[i]}{i}", "6-0", 205,
                                       "1998-01-01", positions[i], "Defense" if role == "Defensive Coverage" else "Offense",
                                       role, round(x, 2), round(y, 2), round(speed, 2), round(abs(speed - prev) / DT, 2),
                                       round(angle % 360, 2), round((angle + rng.normal(0, 12)) % 360, 2),
                                       land - throw_at, round(ball_x, 2), round(ball_y, 2)))
                        prev = speed
                    if score:
                        for f, (x, y, *_) in enumerate(track[throw_at:land]):
                            x, y = mirror(x, y)
                            after.append((game_id, play_id, nfl_id, f + 1, round(x, 2), round(y, 2)))
        pd.DataFrame(before, columns=[
            "game_id", "play_id", "player_to_predict", "nfl_id", "frame_id", "play_direction", "absolute_yardline_number",
            "player_name", "player_height", "player_weight", "player_birth_date", "player_position", "player_side",
            "player_role", "x", "y", "s", "a", "dir", "o", "num_frames_output", "ball_land_x", "ball_land_y",
        ]).to_csv(out / f"input_2023_w{week + 1:02d}.csv", index=False)
        pd.DataFrame(after, columns=["game_id", "play_id", "nfl_id", "frame_id", "x", "y"]).to_csv(
            out / f"output_2023_w{week + 1:02d}.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/simulated")
    ap.add_argument("--games", type=int, default=60)
    ap.add_argument("--plays", type=int, default=30, help="plays per game")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    write_dataset(a.out, a.games, a.plays, a.seed)
    print(f"Wrote {a.games * a.plays} simulated plays to {a.out}")

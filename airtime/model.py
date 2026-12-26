"""A small network that corrects the constant-velocity guess.

    each player's last second of motion --GRU--> a summary per player
    all summaries in the play --attention--> summaries that know about teammates and opponents
    summary + a future time --MLP--> how far off constant velocity will be at that time

Predicting a correction, rather than a position, means the untrained network already
starts at the baseline.
"""
import numpy as np
import torch
from torch import nn

from .data import FIELD_X, FIELD_Y, FPS, HISTORY, ROLES, graded

STATIC = len(ROLES) + 6


def make_batch(plays, device="cpu", mirror=None):
    """Pad plays to the same size. `mirror` flags plays to reflect across the field's long axis."""
    B, P = len(plays), max(len(p.nfl_ids) for p in plays)
    T = max(p.future.shape[1] for p in plays)
    motion = np.zeros((B, P, HISTORY, 7), np.float32)
    static = np.zeros((B, P, STATIC), np.float32)
    start, vel = np.zeros((B, P, 2), np.float32), np.zeros((B, P, 2), np.float32)
    future, weight = np.zeros((B, P, T, 2), np.float32), np.zeros((B, P, T), np.float32)
    absent = np.ones((B, P), bool)
    air_time = np.zeros((B, 1), np.float32)
    for b, play in enumerate(plays):
        n, t = len(play.nfl_ids), play.future.shape[1]
        hist, ball, fut = play.history.copy(), play.ball.copy(), play.future.copy()
        if mirror is not None and mirror[b]:
            hist[..., 1] = np.where(play.seen, FIELD_Y - hist[..., 1], 0)
            hist[..., [3, 5]] *= -1
            ball[1] = FIELD_Y - ball[1]
            fut[..., 1] = FIELD_Y - fut[..., 1]
        now = hist[:, -1, :2]
        motion[b, :n, :, :2] = (hist[..., :2] - now[:, None]) / 5
        motion[b, :n, :, 2:4] = hist[..., 2:4] / 8
        motion[b, :n, :, 4:6] = hist[..., 4:6]
        motion[b, :n, :, 6] = 1
        motion[b, :n][~play.seen] = 0
        static[b, np.arange(n), play.roles] = 1
        static[b, :n, 4:6] = (ball - now) / 15
        static[b, :n, 6:8] = now / (FIELD_X, FIELD_Y)
        static[b, :n, 8] = np.linalg.norm(ball - now, axis=1) / (t / FPS) / 10  # speed needed to reach the ball
        static[b, :n, 9] = t / 20
        start[b, :n], vel[b, :n] = now, hist[:, -1, 2:4]
        future[b, :n, :t], weight[b, :n, :t] = fut, graded(play)
        absent[b, :n] = False
        air_time[b] = t / FPS
    arrays = dict(motion=motion, static=static, start=start, vel=vel, future=future, weight=weight,
                  absent=absent, air_time=air_time)
    return {k: torch.from_numpy(v).to(device) for k, v in arrays.items()}


class MovementModel(nn.Module):
    def __init__(self, width=96, layers=2, heads=4):
        super().__init__()
        self.config = dict(width=width, layers=layers, heads=heads)
        self.motion = nn.GRU(7, width, batch_first=True)
        self.join = nn.Sequential(nn.Linear(width + STATIC, width), nn.GELU())
        block = nn.TransformerEncoderLayer(width, heads, 2 * width, dropout=0.1, batch_first=True, norm_first=True)
        self.interact = nn.TransformerEncoder(block, layers, enable_nested_tensor=False)
        self.decode = nn.Sequential(nn.Linear(width + 3, width), nn.GELU(), nn.Linear(width, width), nn.GELU(),
                                    nn.Linear(width, 2))
        nn.init.zeros_(self.decode[-1].weight)
        nn.init.zeros_(self.decode[-1].bias)

    def forward(self, b):
        B, P, H, F = b["motion"].shape
        T = b["future"].shape[2]
        _, last = self.motion(b["motion"].reshape(B * P, H, F))
        z = self.join(torch.cat([last[-1].reshape(B, P, -1), b["static"]], dim=-1))
        z = self.interact(z, src_key_padding_mask=b["absent"])

        sec = torch.arange(1, T + 1, device=z.device, dtype=z.dtype) / FPS
        frac = (sec / b["air_time"]).clamp(max=1)  # [B, T]
        time = torch.stack([sec.expand(B, T), frac, frac**2], dim=-1)[:, None].expand(B, P, T, 3)
        fix = self.decode(torch.cat([z[:, :, None].expand(B, P, T, z.shape[-1]), time], dim=-1))
        # Scaling by time makes the path leave from the player's true position.
        s = sec[None, None, :, None]
        return b["start"][:, :, None] + b["vel"][:, :, None] * s + fix * s


@torch.no_grad()
def predict(model, plays, batch_size=64):
    device = next(model.parameters()).device
    model.eval()
    out = []
    for i in range(0, len(plays), batch_size):
        chunk = plays[i:i + batch_size]
        pred = model(make_batch(chunk, device)).cpu().numpy()
        out += [pred[j, :len(p.nfl_ids), :p.future.shape[1]] for j, p in enumerate(chunk)]
    return out


def save(model, path):
    torch.save({"config": model.config, "state": model.state_dict()}, path)


def load(path, device="cpu"):
    blob = torch.load(path, map_location=device, weights_only=True)
    model = MovementModel(**blob["config"]).to(device)
    model.load_state_dict(blob["state"])
    return model

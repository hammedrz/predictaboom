"""The ghost: a small recurrent network that predicts where you are about to be."""
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import world as w

HISTORY = 30  # 1 second of frames
LOOKBACK = np.arange(-HISTORY + 2, 1, 2)  # every other one: neighbours are near-identical
HORIZONS = (w.FUSE_FRAMES // 2, w.FUSE_FRAMES)  # the mine uses the last one
MIXTURES = 5  # lets the ghost believe "left OR right" instead of averaging them
SCALE = 300.0  # px per unit of predicted displacement
N_FEAT = 15
RECENT = 120 * w.FPS  # "the last two minutes"


def features(rows):
    """Raw frames (n, ROW) -> network inputs (n, N_FEAT). The mouse cursor is
    deliberately absent: it would show where you intend to go, which is cheating."""
    r = np.asarray(rows, dtype=np.float32).reshape(-1, w.ROW)
    c = r[:, w.COINS:w.COINS + 3 * w.N_COINS].reshape(-1, w.N_COINS, 3).copy()
    c[:, :, 0] -= r[:, None, w.X]
    c[:, :, 1] -= r[:, None, w.Y]
    order = np.hypot(c[:, :, 0], c[:, :, 1]).argsort(1)
    c = np.take_along_axis(c, order[:, :, None], 1) / np.array([SCALE, SCALE, w.COIN_TTL], np.float32)
    return np.concatenate([
        r[:, [w.X]] / w.W * 2 - 1, r[:, [w.Y]] / w.H * 2 - 1,
        r[:, [w.VX, w.VY]] / w.MAX_SPEED,
        c.reshape(len(r), -1),
        r[:, [w.FUSE_LEFT]],
        np.minimum(r[:, [w.SINCE_COIN]], 2) / 2,
    ], 1).astype(np.float32)


class Ghost(nn.Module):
    def __init__(self, hidden=128):
        super().__init__()
        self.gru = nn.GRU(N_FEAT, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(),
                                  nn.Linear(hidden, len(HORIZONS) * MIXTURES * 5))

    def forward(self, x):
        h, _ = self.gru(x)
        o = self.head(h[:, -1]).view(-1, len(HORIZONS), MIXTURES, 5)
        return o[..., 0], o[..., 1:3], o[..., 3:5].clamp(-4, 1.5)  # weights, means, log sigmas

    def loss(self, x, y):
        logit, mu, ls = self(x)
        z = (y[:, :, None] - mu) * torch.exp(-ls)
        comp = -0.5 * (z ** 2).sum(-1) - ls.sum(-1) - math.log(2 * math.pi)
        return -torch.logsumexp(torch.log_softmax(logit, -1) + comp, -1).mean()

    @torch.no_grad()
    def cloud(self, frames, n=200):
        """Sampled future positions in px, shape (horizons, n, 2)."""
        rows = np.asarray(frames[-HISTORY:], np.float32)
        logit, mu, ls = self(torch.from_numpy(features(rows)[LOOKBACK - 1])[None])
        k = torch.multinomial(torch.softmax(logit[0], -1), n, replacement=True)[..., None].expand(-1, -1, 2)
        s = mu[0].gather(1, k) + torch.randn(len(HORIZONS), n, 2) * torch.exp(ls[0].gather(1, k))
        p = s.numpy() * SCALE + rows[-1, [w.X, w.Y]]
        return np.clip(p, 0, [w.W, w.H])

    def aim(self, frames):
        """The spot whose blast circle catches the most of the imagined futures."""
        p = self.cloud(frames)[-1]
        d2 = ((p[:, None] - p[None]) ** 2).sum(-1)
        inside = d2 < w.BLAST_R ** 2
        i = inside.sum(1).argmax()
        return tuple(float(v) for v in p[inside[i]].mean(0))


class Learner:
    """Replay buffer plus optimiser. Labels are free: 0.7 s later, the truth arrives."""

    def __init__(self, seed=None, steps_per_frame=0.25, batch=64, lr=2e-3):
        if seed is not None:
            torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.net = Ghost()
        self.opt = torch.optim.AdamW(self.net.parameters(), lr=lr, weight_decay=1e-3)
        self.steps_per_frame, self.batch = steps_per_frame, batch
        self.feat = np.zeros((4096, N_FEAT), np.float32)
        self.pos = np.zeros((4096, 2), np.float32)
        self.n = 0
        self.seg_start = 0
        self.valid = []  # frames with a full second behind them and a known future
        self.credit = 0.0
        self.steps = 0

    def new_round(self):
        self.seg_start = self.n

    def add(self, rows, credit=True):
        rows = np.asarray(rows, np.float32).reshape(-1, w.ROW)
        if not len(rows):
            return
        while self.n + len(rows) > len(self.feat):
            self.feat = np.concatenate([self.feat, np.zeros_like(self.feat)])
            self.pos = np.concatenate([self.pos, np.zeros_like(self.pos)])
        end = self.n + len(rows)
        self.feat[self.n:end] = features(rows)
        self.pos[self.n:end] = rows[:, [w.X, w.Y]]
        first = max(self.n - HORIZONS[-1], self.seg_start + HISTORY - 1)
        self.valid.extend(range(first, end - HORIZONS[-1]))
        self.n = end
        if credit:  # training is rationed by new data, so idling cannot cause overfitting
            self.credit = min(self.credit + len(rows) * self.steps_per_frame, 300)

    def step(self):
        """One gradient step, half on the last two minutes and half on everything."""
        v = np.asarray(self.valid[-RECENT:]) if self.steps % 2 == 0 else np.asarray(self.valid)
        i = self.rng.choice(v, self.batch)
        x = self.feat[i[:, None] + LOOKBACK]
        y = (self.pos[i[:, None] + np.array(HORIZONS)] - self.pos[i][:, None]) / SCALE
        loss = self.net.loss(torch.from_numpy(x), torch.from_numpy(y))
        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
        self.opt.step()
        self.steps += 1
        return loss.item()

    def train(self, max_steps=10**9):
        done = 0
        while self.credit >= 1 and done < max_steps and len(self.valid) >= self.batch:
            self.step()
            self.credit -= 1
            done += 1
        return done

    def weights(self):
        return {k: v.numpy().copy() for k, v in self.net.state_dict().items()}


def load_weights(net, weights):
    net.load_state_dict({k: torch.from_numpy(np.array(v)) for k, v in weights.items()})


def load_player(learner, folder: Path):
    """Give a new session yesterday's memory. Returns the number of rounds loaded."""
    rounds = sorted(folder.glob("round-*.npz"))
    for f in rounds:
        learner.new_round()
        learner.add(np.load(f)["frames"], credit=False)
    learner.new_round()
    saved = folder / "ghost.npz"
    if saved.exists():
        with np.load(saved) as z:
            load_weights(learner.net, dict(z))
    return len(rounds)
